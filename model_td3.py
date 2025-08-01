"""Light‑weight Actor network for pure TD3.

This file is *additional* — it does **not** overwrite the original ``model.py``.
It only defines ``ActorTD3`` so that ``td3_policy.py`` can import it.
"""

import torch
import torch.nn as nn


class ActorTD3(nn.Module):
    """Simple 3‑layer MLP actor with Tanh output (range ‑1…1)."""

    def __init__(self, state_dim: int, action_dim: int, max_action: float,
                 hidden_sizes=(400, 300)):
        super().__init__()
        h1, h2 = hidden_sizes
        self.net = nn.Sequential(
            nn.Linear(state_dim, h1), nn.ReLU(),
            nn.Linear(h1, h2), nn.ReLU(),
            nn.Linear(h2, action_dim), nn.Tanh()
        )
        self.max_action = float(max_action)

    def forward(self, state):
        return self.net(state) * self.max_action
