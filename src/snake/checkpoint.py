from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from snake.agent import DQNAgent
from snake.config import Config


@dataclass
class Progress:
    """Counters that must survive a restart."""

    step: int = 0
    episode: int = 0
    best_eval: float = float("-inf")


def save_checkpoint(
    path: Path, cfg: Config, agent: DQNAgent, progress: Progress
) -> None:
    obj = {
        "config": cfg.to_dict(),
        "progress": asdict(progress),
        "agent": agent.state_dict(),
    }
    save(obj, path)


def save(obj: dict[str, Any], path: Path) -> None:
    # write to a temporary file first, so an interrupted save never leaves a corrupt file
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def load(path: Path, device: torch.device | str = "cpu") -> dict[str, Any]:
    return torch.load(path, map_location=device, weights_only=True)
