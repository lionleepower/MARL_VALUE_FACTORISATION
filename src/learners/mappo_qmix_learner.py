import copy
import torch as th
import torch.nn as nn
from torch.optim import Adam
from components.episode_buffer import EpisodeBatch
from modules.mixers.qmix import QMixer
from utils.rl_utils import build_td_lambda_targets

class MAPPOQMIXLearner:
    def __init__(self, mac, scheme, logger, args):
        """
        mac: actor 网络（policy），scheme 用来知道 obs/state 维度，logger 用于打点，args 含超参
        """
        self.mac       = mac
        self.scheme    = scheme
        self.logger    = logger
        self.args      = args
        self.n_agents  = args.n_agents

        # -------- (A) PPO actor 部分 --------
        self.agent_params    = list(self.mac.parameters())
        self.agent_optimiser = Adam(self.agent_params, lr=args.lr)

        # -------- (B) QMIX critic 部分 --------
        # 1) local critics: 每个 agent 一个小网络，输出它自己的 Q_i(o_i, a)
        obs_dim = scheme["obs"]["vshape"]

        hid     = args.mixing_embed_dim
        self.local_critics = nn.ModuleList([
            nn.Sequential(
                nn.Linear(obs_dim, hid),
                nn.ReLU(),
                nn.Linear(hid, args.n_actions)   # 输出每个动作的 Q 值
            )
            for _ in range(self.n_agents)
        ])
        # 2) target local critics
        self.target_local_critics = copy.deepcopy(self.local_critics)

        # 3) mixing net QMixer
        self.critic        = QMixer(args)
        self.target_critic = copy.deepcopy(self.critic)

        # 4) 优化器：同时更新 mixing net 和所有 local critics
        self.critic_params    = list(self.critic.parameters()) + list(self.local_critics.parameters())
        self.critic_optimiser = Adam(self.critic_params, lr=args.critic_lr)

        # 统计用
        self.critic_training_steps   = 0
        self.last_target_update_step = 0
        self.log_stats_t             = -self.args.learner_log_interval - 1

    def train(self, batch: EpisodeBatch, t_env: int, episode_num: int):
        # ---------------- (1) 切片 rewards, actions, mask, terminated ----------------
        rewards    = batch["reward"][:, :-1].squeeze(-1)        # [B, T]
        actions    = batch["actions"][:, :-1]                   # [B, T, n_agents, 1]
        mask       = batch["filled"][:, :-1].float().squeeze(-1)# [B, T]
        terminated = batch["terminated"][:, :-1].float().squeeze(-1)  # [B, T]
        mask[:, 1:] = mask[:, 1:] * (1 - terminated[:, :-1])
        mask_expanded = mask.unsqueeze(-1).repeat(1, 1, self.n_agents)  # [B, T, n_agents]

        # ---------------- (2) 保存旧策略概率，用于 PPO ratio ----------------
        old_out = []
        self.mac.init_hidden(batch.batch_size)
        for t in range(batch.max_seq_length - 1):
            old_out.append(self.mac.forward(batch, t=t))
        old_pi       = th.stack(old_out, dim=1)                                # [B, T, n_agents, A]
        old_pi_taken = th.gather(old_pi, dim=3, index=actions).squeeze(3)      # [B, T, n_agents]
        old_log_pi   = th.log(old_pi_taken + 1e-10)                            # [B, T, n_agents]

        # ---------------- (3) 计算 current Q_total（local critics + QMixer） ----------------
        # ---------------- (3) 计算 current Q_total（local critics + QMixer） ----------------
        state_all = batch["state"]  # [B, T+1, state_dim]
        B, T1, state_dim = state_all.shape
        T = T1 - 1
        obs_all = batch["obs"]
        obs_dim = obs_all.shape[-1]

        # 切片出前 T 步
        obs = obs_all[:, :T]  # [B, T, n_agents, state_dim]
        state = state_all[:, :T]  # [B, T, state_dim]

        # 1) 每个 agent 的 local Q_i
        local_qs = []
        for i, qc in enumerate(self.local_critics):
            # flatten 时间和 batch
            qi = qc(obs[:, :, i].reshape(B * T, obs_dim))  # [B*T, A]
            local_qs.append(qi.view(B, T, 1, -1))           # [B, T, 1, A]
        local_qs = th.cat(local_qs, dim=2)                 # [B, T, n_agents, A]

        # 2) 取出实际执行动作的 Q_i
        chosen_qs  = th.gather(local_qs, dim=3, index=actions).squeeze(3)  # [B, T, n_agents]

        # 3) 过 mixing net 得到当前 Q_total
        q_tot_curr = self.critic(chosen_qs, state).squeeze(-1)             # [B, T]

        # ---------------- (4) 计算 target Q_total_all（T+1 步） ----------------
        with th.no_grad():
            # 1) 每个 target local critic 算所有步的 Q_i
            target_local_qs = []
            for i, qc in enumerate(self.target_local_critics):
                qi = qc(obs_all[:, :, i].reshape(B * T1, obs_dim))          # [B*T1, A]
                target_local_qs.append(qi.view(B, T1, 1, -1))              # [B, T+1, 1, A]
            target_local_qs = th.cat(target_local_qs, dim=2)               # [B, T+1, n_agents, A]

            # 2) 对每个 agent 做 max_a
            max_qs_all = target_local_qs.max(dim=3)[0]                     # [B, T+1, n_agents]

            # 3) 混合出 target Q_total_all
            q_tot_target_all = self.target_critic(max_qs_all, state_all).squeeze(-1)  # [B, T+1]






        # ---------------- (5) 构造 TD(λ) targets & critic loss ----------------
        targets     = build_td_lambda_targets(
                          rewards, terminated, mask,
                          q_tot_target_all,
                          1, self.args.gamma, self.args.td_lambda
                      )     # [B, T]
        td_error    = targets.detach() - q_tot_curr  # [B, T]
        critic_loss = (td_error.pow(2) * mask).sum() / mask.sum()

        # 更新 local critics + mixing net
        self.critic_optimiser.zero_grad()
        critic_loss.backward()
        critic_grad_norm = th.nn.utils.clip_grad_norm_(self.critic_params, self.args.grad_norm_clip)
        self.critic_optimiser.step()

        # ---------------- (6) PPO actor 更新 ----------------
        advantages = td_error.detach().unsqueeze(-1)  # [B, T, 1]
        # 归一化 advantage
        flat_adv = advantages[mask.bool().unsqueeze(-1)]  # mask.unsqueeze(-1) 变 [B,T,1]
        adv_mean = flat_adv.mean()
        adv_std = flat_adv.std(unbiased=False) + 1e-8
        advantages = (advantages - adv_mean) / adv_std

        # 多轮 PPO 更新
        for _ in range(self.args.ppo_epoch):
            # 重算当前策略 π
            mac_out = []
            self.mac.init_hidden(batch.batch_size)
            for t in range(batch.max_seq_length - 1):
                mac_out.append(self.mac.forward(batch, t=t))
            pi = th.stack(mac_out, dim=1)  # [B, T, n_agents, A]
            pi_taken = th.gather(pi, dim=3, index=actions).squeeze(3)
            log_pi = th.log(pi_taken + 1e-10)  # [B, T, n_agents]

            ratio = th.exp(log_pi - old_log_pi.detach())  # [B, T, n_agents]
            surr1 = ratio * advantages
            surr2 = th.clamp(ratio,
                             1 - self.args.clip_param,
                             1 + self.args.clip_param) * advantages
            entropy = -(pi * th.log(pi + 1e-10)).sum(-1)  # [B, T, n_agents]
            policy_loss = -(
                    (th.min(surr1, surr2) + self.args.entropy_coef * entropy)
                    * mask_expanded
            ).sum() / mask_expanded.sum()

            self.agent_optimiser.zero_grad()
            policy_loss.backward()
            agent_grad_norm = th.nn.utils.clip_grad_norm_(
                self.agent_params, self.args.grad_norm_clip)
            self.agent_optimiser.step()

        # ---------------- (7) 定期更新 target networks ----------------
        self.critic_training_steps += 1
        if (self.critic_training_steps - self.last_target_update_step
                >= self.args.target_update_interval):
            # 更新 local critics 的 target
            for tgt, src in zip(self.target_local_critics, self.local_critics):
                tgt.load_state_dict(src.state_dict())
            # 更新 mixing net 的 target
            self.target_critic.load_state_dict(self.critic.state_dict())
            self.last_target_update_step = self.critic_training_steps

        # ---------------- (8) Logging ----------------
        if t_env - self.log_stats_t >= self.args.learner_log_interval:
            self.logger.log_stat("critic_loss", critic_loss.item(), t_env)
            self.logger.log_stat("critic_grad_norm", critic_grad_norm.item(), t_env)
            self.logger.log_stat("policy_loss", policy_loss.item(), t_env)
            self.logger.log_stat("agent_grad_norm", agent_grad_norm.item(), t_env)
            adv_mean = (advantages.squeeze(-1) * mask).sum().item() / mask.sum().item()
            self.logger.log_stat("advantage_mean", adv_mean, t_env)
            self.log_stats_t = t_env

    def cuda(self):
        """把所有网络都搬到 GPU"""
        self.mac.cuda()
        self.critic.cuda()
        self.target_critic.cuda()
        for lc in self.local_critics:
            lc.cuda()
        for lc in self.target_local_critics:
            lc.cuda()

    def save_models(self, path):
        """把 actor、critic、local critics 及优化器全部存一下"""
        self.mac.save_models(path)
        th.save(self.local_critics.state_dict(),      f"{path}/local_critics.th")
        th.save(self.critic.state_dict(),             f"{path}/mixer.th")
        th.save(self.agent_optimiser.state_dict(),    f"{path}/agent_opt.th")
        th.save(self.critic_optimiser.state_dict(),   f"{path}/critic_opt.th")

    def load_models(self, path):
        """加载所有模型参数，并同步 target 网络"""
        self.mac.load_models(path)
        self.local_critics.load_state_dict(th.load(f"{path}/local_critics.th",
                                                   map_location=lambda s,l: s))
        self.critic.load_state_dict(th.load(f"{path}/mixer.th",
                                           map_location=lambda s,l: s))
        self.agent_optimiser.load_state_dict(th.load(f"{path}/agent_opt.th",
                                                    map_location=lambda s,l: s))
        self.critic_optimiser.load_state_dict(th.load(f"{path}/critic_opt.th",
                                                     map_location=lambda s,l: s))
        # 同步 target nets
        for tgt, src in zip(self.target_local_critics, self.local_critics):
            tgt.load_state_dict(src.state_dict())
        self.target_critic.load_state_dict(self.critic.state_dict())
