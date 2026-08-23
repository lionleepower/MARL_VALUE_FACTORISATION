import copy
import torch as th
from torch.optim import Adam
from components.episode_buffer import EpisodeBatch
from modules.critics import REGISTRY as critic_registry
from utils.rl_utils import build_td_lambda_targets

# 保留 MAPPO 的策略梯度更新机制，同时将 Critic 的全局值函数改为多个 agent 局部值的加和（即 VDN-style decomposition
class MAPPOVDNLearner:
    def __init__(self, mac, scheme, logger, args):
        self.args = args
        self.n_agents = args.n_agents
        self.mac = mac
        self.logger = logger

        self.agent_params = list(mac.parameters())
        self.agent_optimiser = Adam(params=self.agent_params, lr=args.lr)

        self.critic = critic_registry[args.critic_type](scheme, args)
        self.target_critic = copy.deepcopy(self.critic)
        self.critic_params = list(self.critic.parameters())
        self.critic_optimiser = Adam(params=self.critic_params, lr=args.critic_lr)

        self.critic_training_steps = 0
        self.last_target_update_step = 0
        self.log_stats_t = -self.args.learner_log_interval - 1

    def train(self, batch: EpisodeBatch, t_env: int, episode_num: int):
        rewards = batch["reward"][:, :-1].squeeze(-1)
        actions = batch["actions"][:, :-1]
        mask = batch["filled"][:, :-1].float().squeeze(-1)
        terminated = batch["terminated"][:, :-1].float().squeeze(-1)

        mask[:, 1:] = mask[:, 1:] * (1 - terminated[:, :-1])
        mask_expanded = mask.unsqueeze(-1).repeat(1, 1, self.n_agents)

        # Get old action probabilities
        old_mac_out = []
        self.mac.init_hidden(batch.batch_size)
        for t in range(batch.max_seq_length - 1):
            agent_outs = self.mac.forward(batch, t=t)
            old_mac_out.append(agent_outs)
        old_pi = th.stack(old_mac_out, dim=1)
        old_pi_taken = th.gather(old_pi, dim=3, index=actions).squeeze(3)
        old_log_pi_taken = th.log(old_pi_taken + 1e-10)

        # Use obs instead of state,主要改动
        ## critic 输入改为 obs，输出改为每个 agent 的 V 值，然后 sum
        # obs 维度为 [B, T+1, n_agents, obs_dim]，每个 agent 输入自己的观测。
        # 使用每个 agent 对应的 critic 网络分别计算 local V_i。
        # 所有 V_i 相加形成 V_total，模拟了 VDN 的分解形式。
        obs = batch["obs"]
        target_vals = self.target_critic(obs).sum(dim=2)  # [B, T+1]
        targets = build_td_lambda_targets(rewards, terminated, mask, target_vals, 1,
                                          self.args.gamma, self.args.td_lambda)


        #Critic 输出 shape 是 [B, T, n_agents]，在外部 sum(dim=2) 即实现了 ∑V_i 的求和
        #使用每个智能体自己的局部信息，计算局部价值，再求和得到全局估值
        values = self.critic(obs)[:, :-1].sum(dim=2)  # [B, T]

        td_error = targets.detach() - values
        critic_loss = ((td_error ** 2) * mask).sum() / mask.sum()

        self.critic_optimiser.zero_grad()
        critic_loss.backward()
        critic_grad_norm = th.nn.utils.clip_grad_norm_(self.critic_params, self.args.grad_norm_clip)
        self.critic_optimiser.step()

        advantages = td_error.detach().unsqueeze(-1)

        for _ in range(self.args.ppo_epoch):
            mac_out = []
            self.mac.init_hidden(batch.batch_size)
            for t in range(batch.max_seq_length - 1):
                agent_outs = self.mac.forward(batch, t=t)
                mac_out.append(agent_outs)
            pi = th.stack(mac_out, dim=1)

            pi_taken = th.gather(pi, dim=3, index=actions).squeeze(3)
            log_pi_taken = th.log(pi_taken + 1e-10)
            ratio = th.exp(log_pi_taken - old_log_pi_taken.detach())

            surr1 = ratio * advantages
            surr2 = th.clamp(ratio, 1 - self.args.clip_param, 1 + self.args.clip_param) * advantages
            entropy = -(pi * th.log(pi + 1e-10)).sum(-1)
            policy_loss = -((th.min(surr1, surr2) + self.args.entropy_coef * entropy) * mask_expanded).sum() / mask_expanded.sum()

            self.agent_optimiser.zero_grad()
            policy_loss.backward()
            agent_grad_norm = th.nn.utils.clip_grad_norm_(self.agent_params, self.args.grad_norm_clip)
            self.agent_optimiser.step()

        if (self.critic_training_steps - self.last_target_update_step) >= self.args.target_update_interval:
            self.target_critic.load_state_dict(self.critic.state_dict())
            self.last_target_update_step = self.critic_training_steps

        self.critic_training_steps += 1

        if t_env - self.log_stats_t >= self.args.learner_log_interval:
            self.logger.log_stat("critic_loss", critic_loss.item(), t_env)
            self.logger.log_stat("critic_grad_norm", critic_grad_norm.item(), t_env)
            self.logger.log_stat("policy_loss", policy_loss.item(), t_env)
            self.logger.log_stat("agent_grad_norm", agent_grad_norm.item(), t_env)
            self.logger.log_stat("advantage_mean", (advantages * mask_expanded).sum().item() / mask_expanded.sum().item(), t_env)
            self.log_stats_t = t_env

    def cuda(self):
        self.mac.cuda()
        self.critic.cuda()
        self.target_critic.cuda()

    def save_models(self, path):
        self.mac.save_models(path)
        th.save(self.critic.state_dict(), f"{path}/critic.th")
        th.save(self.agent_optimiser.state_dict(), f"{path}/agent_opt.th")
        th.save(self.critic_optimiser.state_dict(), f"{path}/critic_opt.th")

    def load_models(self, path):
        self.mac.load_models(path)
        self.critic.load_state_dict(th.load(f"{path}/critic.th", map_location=lambda storage, loc: storage))
        self.target_critic.load_state_dict(self.critic.state_dict())
        self.agent_optimiser.load_state_dict(th.load(f"{path}/agent_opt.th", map_location=lambda storage, loc: storage))
        self.critic_optimiser.load_state_dict(th.load(f"{path}/critic_opt.th", map_location=lambda storage, loc: storage))
