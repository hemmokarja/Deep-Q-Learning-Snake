from typing import Any, NamedTuple

import torch
from torch import Tensor

from snake.env import State


class Batch(NamedTuple):
    state: State
    action: Tensor  # [B] int64
    reward: Tensor  # [B] float32
    next_state: State
    terminated: Tensor  # [B] bool


class ReplayBuffer:
    """Fixed-capacity ring buffer with uniform sampling.

    A state is a uint8 grid plus head and heading (about 0.7 KB for 24x30), not the
    rendered egocentric view (59x59x4). The view is built on the device when a batch is
    used.
    """

    def __init__(self, capacity: int, height: int, width: int, seed: int) -> None:
        self.capacity = capacity
        self.pos = 0
        self.size = 0
        self.generator = torch.Generator().manual_seed(seed)
        self.data: dict[str, Tensor] = {
            "grid": torch.zeros(
                (capacity, height, width), dtype=torch.uint8
            ),  # [N, H, W]
            "head": torch.zeros((capacity, 2), dtype=torch.long),  # [N, 2]
            "direction": torch.zeros(capacity, dtype=torch.long),  # [N]
            "action": torch.zeros(capacity, dtype=torch.long),  # [N]
            "reward": torch.zeros(capacity, dtype=torch.float32),  # [N]
            "terminated": torch.zeros(capacity, dtype=torch.bool),  # [N]
            "next_grid": torch.zeros(
                (capacity, height, width), dtype=torch.uint8
            ),  # [N, H, W]
            "next_head": torch.zeros((capacity, 2), dtype=torch.long),  # [N, 2]
            "next_direction": torch.zeros(capacity, dtype=torch.long),  # [N]
        }

    def __len__(self) -> int:
        return self.size

    def add(
        self,
        state: State,
        action: int,
        reward: float,
        next_state: State,
        terminated: bool,
    ) -> None:
        row = {
            "grid": state.grid,
            "head": state.head,
            "direction": state.direction,
            "action": action,
            "reward": reward,
            "terminated": terminated,
            "next_grid": next_state.grid,
            "next_head": next_state.head,
            "next_direction": next_state.direction,
        }
        for key, value in row.items():
            self.data[key][self.pos] = value
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, device: torch.device) -> Batch:
        index = torch.randint(self.size, (batch_size,), generator=self.generator)  # [B]
        d = {key: value[index].to(device) for key, value in self.data.items()}
        return Batch(
            state=State(d["grid"], d["head"], d["direction"]),
            action=d["action"],
            reward=d["reward"],
            next_state=State(d["next_grid"], d["next_head"], d["next_direction"]),
            terminated=d["terminated"],
        )

    def state_dict(self) -> dict[str, Any]:
        # Clone, because saving a slice would save the whole underlying storage.
        filled = {key: value[: self.size].clone() for key, value in self.data.items()}
        return {"pos": self.pos, "size": self.size, **filled}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.pos, self.size = state_dict["pos"], state_dict["size"]
        for key, value in self.data.items():
            value[: self.size] = state_dict[key]
