import math
import random

import torch
import torch.nn as nn


class ResidualMLPBlock(nn.Module):
    """Pre-LN residual MLP block for stable optimization on vector observations."""

    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.0):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.act = nn.SiLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        h = self.act(self.fc1(h))
        h = self.dropout(h)
        h = self.fc2(h)
        return x + h


class ModernDQN(nn.Module):
    """
    Mainstream DQN backbone:
    1) input projection + LayerNorm
    2) residual MLP trunk
    3) dueling value/advantage heads
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        stack_size: int = 1,
        hidden_dim: int = 512,
        num_blocks: int = 3,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.stack_size = stack_size
        self.input_dim = obs_dim * stack_size

        self.input_proj = nn.Sequential(
            nn.Linear(self.input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )

        self.blocks = nn.ModuleList(
            [ResidualMLPBlock(hidden_dim, hidden_dim * 2, dropout=dropout) for _ in range(num_blocks)]
        )

        self.trunk_norm = nn.LayerNorm(hidden_dim)

        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

        self.adv_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, act_dim),
        )

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=math.sqrt(2.0))
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

        # Keep final Q scale small at the beginning of training.
        nn.init.orthogonal_(self.value_head[-1].weight, gain=0.01)
        nn.init.orthogonal_(self.adv_head[-1].weight, gain=0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x)
        for block in self.blocks:
            h = block(h)

        h = self.trunk_norm(h)
        value = self.value_head(h)
        advantage = self.adv_head(h)
        q = value + (advantage - advantage.mean(dim=-1, keepdim=True))
        return q


def action_select(epsilon_start, train_step, action, decay_steps=500000):
    bias = -math.log(epsilon_start)
    probability = math.exp(-(train_step / decay_steps + bias))
    probability = max(probability, 0.2)
    if random.random() < probability:
        choice = random.randint(0, action.shape[0] - 1)
    else:
        choice = action.argmax().item()
    return choice
