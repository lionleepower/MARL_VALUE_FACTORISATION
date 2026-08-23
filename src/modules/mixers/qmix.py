import torch as th
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# QMixer 是一种非线性但单调的 Q-value 混合网络（mixing network）。它的作用是：
#将每个智能体的 Q 值 Q i和全局状态 s 输入，输出一个总的联合 Q 值,Q total，用于指导多智能体系统的协作行为。
# 可表达agent间非线性协作关系
# 保持单调性：，避免策略退化
# 借助超网络（hypernet）实现结构自适应


class QMixer(nn.Module):
    def __init__(self, args):
        super(QMixer, self).__init__()
        # 获取智能体数量、全局状态维度、隐藏层维度（嵌入维度）
        self.args = args
        self.n_agents = args.n_agents
        self.state_dim = int(np.prod(args.state_shape))
        self.embed_dim = args.mixing_embed_dim

        #构建超网络 hypernet 生成权重
        if getattr(args, "hypernet_layers", 1) == 1:
            # 只使用一层超网络时，直接用state映射出用于mixing的权重参数：
            # 第一层w1（输入到hidden）大小是[n_agents, embed_dim]
            self.hyper_w_1 = nn.Linear(self.state_dim, self.embed_dim * self.n_agents)
            # 第二层w_final（hidden到输出）大小是[embed_dim, 1]
            self.hyper_w_final = nn.Linear(self.state_dim, self.embed_dim)
            # 可选更深的超网络层，用来增强状态对权重的影响力
            # hypernet_embed是超网络隐藏层的维度
        elif getattr(args, "hypernet_layers", 1) == 2:
            hypernet_embed = self.args.hypernet_embed
            self.hyper_w_1 = nn.Sequential(nn.Linear(self.state_dim, hypernet_embed),
                                           nn.ReLU(),
                                           nn.Linear(hypernet_embed, self.embed_dim * self.n_agents))
            self.hyper_w_final = nn.Sequential(nn.Linear(self.state_dim, hypernet_embed),
                                           nn.ReLU(),
                                           nn.Linear(hypernet_embed, self.embed_dim))
        elif getattr(args, "hypernet_layers", 1) > 2:
            raise Exception("Sorry >2 hypernet layers is not implemented!")
        else:
            raise Exception("Error setting number of hypernet layers.")

        # State dependent bias for hidden layer，构建偏置和 state-dependent bias
        #生成第一层的 bias：大小是 [1, embed_dim]，与第一层输出形状一致
        self.hyper_b_1 = nn.Linear(self.state_dim, self.embed_dim)

        # V(s) instead of a bias for the last layers
        #V(s) 是最终输出的 bias 项，类似于一个 baseline 或 state 相关偏置
        self.V = nn.Sequential(nn.Linear(self.state_dim, self.embed_dim),
                               nn.ReLU(),
                               nn.Linear(self.embed_dim, 1))

    def forward(self, agent_qs, states):
        #agent_qs: 每个 agent 的 Q 值（形状 [B, T, n_agents]）
        #reshape 成 [B*T, 1, n_agents] 方便与 weight 做 batch 矩阵乘法
        bs = agent_qs.size(0)
        states = states.reshape(-1, self.state_dim)
        agent_qs = agent_qs.reshape(-1, 1, self.n_agents)

        # First layer第一层线性组合
        #Q 值 Q i与状态生成的权重 W 1相乘（加偏置） → 得到一个中间表示
        # 使用 ELU 非线性激活增强表达能力
        # abs() 保证单调性（避免某个 Q_i 增大时 Q_total 反而变小）
        w1= F.softplus(self.hyper_w_1(states)) # [B*T, n_agents * embed_dim]
        b1 = self.hyper_b_1(states)# [B*T, 1, embed_dim]
        w1 = w1.reshape(-1, self.n_agents, self.embed_dim)# [B*T, n_agents, embed_dim]
        b1 = b1.reshape(-1, 1, self.embed_dim)
        hidden = F.elu(th.bmm(agent_qs, w1) + b1)# [B*T, 1, embed_dim]

        # Second layer第二层 + 输出
        #使用第二层权重将 hidden 层输出投影为标量
        # 添加 V(s) 偏置（进一步增强状态感知能力）
        # reshape 回 batch 形式
        w_final = F.softplus(self.hyper_w_final(states))
        w_final = w_final.reshape(-1, self.embed_dim, 1)
        # State-dependent bias
        v = self.V(states).reshape(-1, 1, 1)
        # Compute final output
        y = th.bmm(hidden, w_final) + v
        # Reshape and return
        q_tot = y.reshape(bs, -1, 1)
        return q_tot
