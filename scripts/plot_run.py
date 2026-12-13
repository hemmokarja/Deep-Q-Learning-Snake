"""Plot the training curves of a run.

uv run python scripts/plot_run.py runs/<run>          # writes runs/<run>/plot.png
uv run python scripts/plot_run.py runs/<run> --show   # and opens it in a window
"""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import tyro
from tyro.conf import Positional

PANELS = (
    ("score", "Score"),
    ("length", "Episode length (steps)"),
    ("loss", "TD loss (Huber, log scale)"),
    ("q", "Mean Q(s, a) of sampled batches"),
)


def _read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def _series(rows: list[dict[str, str]], key: str) -> tuple[list[int], list[float]]:
    """Steps and values of a column, skipping blank cells (e.g. loss before learning starts)."""
    pairs = [(int(row["step"]), float(row[key])) for row in rows if row[key]]
    return [step for step, _ in pairs], [value for _, value in pairs]


def _rolling_mean(values: list[float], window: int) -> list[float]:
    """Mean of the last `window` values at each point (fewer at the start)."""
    x = torch.tensor(values, dtype=torch.float64)  # [N]
    cumsum = torch.cat([x.new_zeros(1), x.cumsum(0)])  # [N + 1]
    end = torch.arange(1, len(x) + 1)  # [N]
    start = (end - window).clamp(min=0)  # [N]
    return ((cumsum[end] - cumsum[start]) / (end - start)).tolist()  # [N]


def main(run_dir: Positional[Path], window: int = 100, show: bool = False) -> None:
    """Plot metrics.csv and eval.csv of a run to <run_dir>/plot.png.

    Args:
        run_dir: Run directory created by training.
        window: Number of episodes in the rolling mean.
        show: Also open the figure in a window.
    """
    episodes = _read_rows(run_dir / "metrics.csv")
    if not episodes:
        raise SystemExit(f"No episodes logged in {run_dir}.")
    evals = _read_rows(run_dir / "eval.csv")

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True)
    for ax, (key, title) in zip(axes.flat, PANELS, strict=True):
        steps, values = _series(episodes, key)
        ax.plot(
            steps,
            values,
            ".",
            markersize=3,
            alpha=0.25,
            color="tab:blue",
            label="episode",
        )
        ax.plot(
            steps,
            _rolling_mean(values, window),
            color="tab:blue",
            label=f"mean of last {window} episodes",
        )
        ax.set_title(title)
        ax.grid(alpha=0.3)

    eval_steps, eval_scores = _series(evals, "mean_score")
    axes[0, 0].plot(
        eval_steps,
        eval_scores,
        "o-",
        markersize=4,
        color="tab:red",
        label="greedy eval (mean)",
    )
    axes[0, 0].legend(loc="upper left")
    axes[1, 0].set_yscale("log")
    for ax in axes[1]:
        ax.set_xlabel("environment step")

    fig.suptitle(run_dir.name)
    fig.tight_layout()
    path = run_dir / "plot.png"
    fig.savefig(path, dpi=120)
    print(f"Saved {path}")
    if show:
        plt.show()


if __name__ == "__main__":
    tyro.cli(main)
