"""Additive local-value critic used by MAPPO-VDN."""

import torch
import torch.nn as nn


class MAPPOVDNCritic(nn.Module):
    def __init__(self, scheme, args):
        super().__init__()
        self.n_agents = args.n_agents
        self.obs_dim = scheme["obs"]["vshape"]
        self.agent_nets = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(self.obs_dim, 128),
                    nn.ReLU(),
                    nn.Linear(128, 128),
                    nn.ReLU(),
                    nn.Linear(128, 1),
                )
                for _ in range(self.n_agents)
            ]
        )

    def forward(self, observations):
        batch_size, sequence_length, n_agents, obs_dim = observations.shape
        if n_agents != self.n_agents or obs_dim != self.obs_dim:
            raise ValueError(
                f"expected observations [B, T, {self.n_agents}, {self.obs_dim}], "
                f"got {tuple(observations.shape)}"
            )
        values = []
        for agent_id, network in enumerate(self.agent_nets):
            agent_obs = observations[:, :, agent_id].reshape(-1, obs_dim)
            values.append(network(agent_obs).view(batch_size, sequence_length, 1))
        return torch.cat(values, dim=-1)
