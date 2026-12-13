from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Literal

import torch
import tyro


@dataclass(frozen=True)
class Config:
    """Deep Q-learning Snake: train from scratch, resume a checkpoint, or watch an agent play."""

    # Run control (never inherited from a checkpoint)

    # Checkpoint (.pt) to load. None starts from scratch.
    checkpoint: Path | None = None
    # Learn with ε-greedy exploration and gradient updates. --no-learn only plays.
    learn: bool = True
    # Show the game window. Without it the game runs headless at full speed.
    gui: bool = False
    # GUI speed in steps per second (0 = uncapped).
    fps: int = 30
    # Stop after this many episodes (None = no limit).
    max_episodes: int | None = None
    # Exploration rate when not learning.
    play_epsilon: float = 0.0
    # Compute device. auto picks cuda, then mps, then cpu.
    device: Literal["auto", "cpu", "mps", "cuda"] = "auto"
    # Train with bfloat16 autocast on cuda. Ignored on other devices.
    amp: bool = True
    # Print a training summary every this many steps.
    log_every: int = 10_000

    # Run directory

    # New training runs are created in a timestamped directory under this one.
    runs_dir: Path = Path("runs")
    # Seed for weight init, the environments, exploration and replay sampling.
    seed: int = 0

    # Environment

    # Board height in cells.
    height: int = 24
    # Board width in cells.
    width: int = 30
    # Truncate an episode after starvation_factor * height * width steps without food.
    starvation_factor: float = 1.0
    # Reward for eating food.
    reward_food: float = 1.0
    # Reward for hitting a wall or the body.
    reward_death: float = -1.0

    # Network

    # Output channels of the 3x3 convolutions (stride 1, no pooling).
    conv_channels: tuple[int, ...] = (32, 32, 32)
    # Channels of the final 1x1 convolution, which keeps the flattened layer small.
    reduce_channels: int = 8
    # Units in the hidden fully connected layer.
    hidden_size: int = 256

    # Learning

    # Stop training after this many environment steps (counted across resumes).
    total_steps: int = 1_000_000
    # Discount factor.
    gamma: float = 0.99
    # Adam learning rate.
    lr: float = 1e-4
    # Transitions per gradient update.
    batch_size: int = 32
    # Replay buffer capacity in transitions.
    buffer_size: int = 100_000
    # Start gradient updates once the replay buffer holds this many transitions.
    learning_starts: int = 20_000
    # Environment steps per gradient update.
    train_every: int = 4
    # Soft target update rate: target <- (1 - tau) * target + tau * policy after
    # every gradient update.
    tau: float = 0.005
    # Max global gradient norm (None = no clipping).
    grad_clip: float | None = None
    # Initial exploration rate.
    eps_start: float = 1.0
    # Final exploration rate, kept after the decay.
    eps_end: float = 0.02
    # Steps over which ε decays linearly from eps_start to eps_end.
    eps_decay_steps: int = 250_000

    # Evaluation and checkpoints

    # Every this many steps: greedy evaluation, save latest.pt, and best.pt if the
    # evaluation improved.
    eval_every: int = 50_000
    # Greedy episodes per evaluation.
    eval_episodes: int = 10
    # Save the replay buffer next to latest.pt, so a resumed run keeps its experience.
    save_replay: bool = True

    @property
    def starvation_limit(self) -> int:
        return round(self.starvation_factor * self.height * self.width)

    def to_dict(self) -> dict[str, Any]:
        return {
            key: str(value) if isinstance(value, Path) else value
            for key, value in asdict(self).items()
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Config":
        paths = {
            key: Path(data[key])
            for key in ("checkpoint", "runs_dir")
            if data[key] is not None
        }
        return cls(**{**data, **paths})


# Fields that describe how to run, not what was trained. They are never taken from
# a checkpoint.
RUNTIME_FIELDS = (
    "checkpoint",
    "learn",
    "gui",
    "fps",
    "max_episodes",
    "play_epsilon",
    "device",
    "amp",
    "log_every",
)

# Fields that must match the checkpoint, since the saved weights and replay buffer
# depend on them.
FIXED_FIELDS = (
    "height",
    "width",
    "conv_channels",
    "reduce_channels",
    "hidden_size",
    "buffer_size",
)


def parse_config() -> Config:
    """Parse the command line.

    With --checkpoint, the checkpoint's config supplies the defaults, so a resumed run
    keeps its hyperparameters unless a flag overrides them. Runtime fields always
    default to the values above.
    """
    cfg = tyro.cli(Config)
    if cfg.checkpoint is None:
        return cfg

    saved = Config.from_dict(
        torch.load(cfg.checkpoint, map_location="cpu", weights_only=True, mmap=True)[
            "config"
        ]
    )
    runtime = {name: getattr(cfg, name) for name in RUNTIME_FIELDS}
    cfg = tyro.cli(Config, default=replace(saved, **runtime))

    changed = [
        name for name in FIXED_FIELDS if getattr(cfg, name) != getattr(saved, name)
    ]
    if changed:
        raise SystemExit(
            f"Cannot change {', '.join(changed)} when loading a checkpoint."
        )
    return cfg
