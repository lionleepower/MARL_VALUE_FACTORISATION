"""Centralised state-value critic used by the MAPPO baseline."""

import torch.nn as nn


class MAPPOCritic(nn.Module):
    def __init__(self, scheme, args):
        super().__init__()
        input_shape = scheme["state"]["vshape"]
        self.network = nn.Sequential(
            nn.Linear(input_shape, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward(self, states):
        batch_size, sequence_length, state_dim = states.shape
        values = self.network(states.reshape(-1, state_dim))
        return values.view(batch_size, sequence_length, 1)
