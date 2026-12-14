import os
from pathlib import Path

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import pygame
import torch
import tyro
from PIL import Image
from tyro.conf import Positional

from snake.agent import DQNAgent
from snake.checkpoint import load
from snake.config import Config
from snake.env import Cell, SnakeEnv
from snake.render import CELL_SIZE, draw_frame

Frame = tuple[tuple[Cell, ...], Cell, int]  # body, food, score


def _play(agent: DQNAgent, env: SnakeEnv) -> list[Frame]:
    """Play one greedy episode and return a snapshot of every step."""
    state = env.reset()
    frames = [(tuple(env.body), env.food, env.score)]
    while True:
        state, _, terminated, truncated = env.step(agent.act(state, epsilon=0.0))
        frames.append((tuple(env.body), env.food, env.score))
        if terminated or truncated:
            return frames


def main(
    checkpoint: Positional[Path],
    out: Path = Path("assets/snake.gif"),
    episodes: int = 100,
    seed: int = 0,
    fps: int = 25,
    hold_ms: int = 2000,
) -> None:
    """Play greedy episodes and save the highest-scoring one as a GIF.

    Args:
        checkpoint: Checkpoint (.pt) to load.
        out: Output GIF path.
        episodes: Number of episodes to play. The best one is recorded.
        seed: Seed for the food positions.
        fps: Playback speed in steps per second.
        hold_ms: How long the last frame is shown before the GIF loops.
    """
    data = load(checkpoint)
    cfg = Config.from_dict(data["config"])
    agent = DQNAgent(cfg, torch.device("cpu"))
    agent.load_state_dict(data["agent"])

    env = SnakeEnv(
        cfg.height,
        cfg.width,
        cfg.reward_food,
        cfg.reward_death,
        cfg.starvation_limit,
        seed=seed,
    )
    best: list[Frame] = []
    for episode in range(episodes):
        frames = _play(agent, env)
        print(f"episode {episode + 1:>3} | score {env.score:>3} | length {env.steps}")
        if not best or frames[-1][2] > best[-1][2]:
            best = frames

    pygame.font.init()
    font = pygame.font.SysFont("arial", 20)
    surface = pygame.Surface((cfg.width * CELL_SIZE, cfg.height * CELL_SIZE))
    images: list[Image.Image] = []
    for body, food, score in best:
        draw_frame(surface, font, body, food, f"Score {score}")
        rgb = Image.frombytes(
            "RGB", surface.get_size(), pygame.image.tobytes(surface, "RGB")
        )
        # A shared palette keeps the colors identical across frames
        images.append(
            rgb.quantize(16) if not images else rgb.quantize(palette=images[0])
        )

    durations = [1000 // fps] * (len(images) - 1) + [hold_ms]
    out.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(
        out, save_all=True, append_images=images[1:], duration=durations, loop=0
    )
    print(f"Saved {out} (score {best[-1][2]}, {len(images)} frames)")


if __name__ == "__main__":
    tyro.cli(main)
