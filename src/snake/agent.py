from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from snake.config import Config
from snake.env import N_ACTIONS, State
from snake.model import QNetwork
from snake.replay import Batch


def epsilon_at(step: int, cfg: Config) -> float:
    """Linear decay from eps_start to eps_end over eps_decay_steps, then constant."""
    fraction = min(step / cfg.eps_decay_steps, 1.0)
    return cfg.eps_start + fraction * (cfg.eps_end - cfg.eps_start)


class DQNAgent:
    def __init__(self, cfg: Config, device: torch.device) -> None:
        self.cfg = cfg
        self.device = device
        self.policy = self._build_network()
        self.target = self._build_network()
        self.target.load_state_dict(self.policy.state_dict())
        self.target.requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=cfg.lr)
        self.generator = torch.Generator().manual_seed(cfg.seed + 1)
        self.use_amp = cfg.amp and device.type == "cuda"

    def _build_network(self) -> QNetwork:
        cfg = self.cfg
        return QNetwork(
            cfg.height,
            cfg.width,
            cfg.conv_channels,
            cfg.reduce_channels,
            cfg.hidden_size,
        ).to(self.device)

    @torch.no_grad()
    def act(self, state: State, epsilon: float) -> int:
        if torch.rand((), generator=self.generator) < epsilon:
            return int(torch.randint(N_ACTIONS, (), generator=self.generator))
        q = self.policy(state.unsqueeze(0).to(self.device))  # [1, A]
        return int(q.argmax(1))

    def update(self, batch: Batch) -> tuple[float, float]:
        """One gradient step on a batch. Returns (loss, mean Q of the taken actions)."""
        # [B]

        autocast = torch.autocast(
            self.device.type, dtype=torch.bfloat16, enabled=self.use_amp
        )

        # q of taken action
        with autocast:
            qs = self.policy(batch.state).float()  # [B, A]
            q = qs.gather(1, batch.action.unsqueeze(1)).squeeze(1)  # [B]

        with torch.no_grad(), autocast:
            # Double DQN: the policy net picks the next action, the target net scores it
            next_action = self.policy(batch.next_state).argmax(1, keepdim=True)  # [B,1]
            next_qs = self.target(batch.next_state).float()  # [B, A]
            next_q = next_qs.gather(1, next_action).squeeze(1)  # [B]
            target = batch.reward + self.cfg.gamma * next_q * ~batch.terminated  # [B]

        loss = F.smooth_l1_loss(q, target)  # []

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if self.cfg.grad_clip is not None:
            nn.utils.clip_grad_norm_(self.policy.parameters(), self.cfg.grad_clip)
        self.optimizer.step()
        self._soft_update()

        return loss.item(), q.mean().item()

    @torch.no_grad()
    def _soft_update(self) -> None:
        for target, policy in zip(
            self.target.parameters(), self.policy.parameters(), strict=True
        ):
            target.lerp_(policy, self.cfg.tau)

    def state_dict(self) -> dict[str, Any]:
        return {
            "policy": self.policy.state_dict(),
            "target": self.target.state_dict(),
            "optimizer": self.optimizer.state_dict(),
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.policy.load_state_dict(state_dict["policy"])
        self.target.load_state_dict(state_dict["target"])
        self.optimizer.load_state_dict(state_dict["optimizer"])
        for group in self.optimizer.param_groups:
            group["lr"] = self.cfg.lr  # --lr may override the checkpoint's value
