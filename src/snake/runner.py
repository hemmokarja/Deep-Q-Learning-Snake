import json
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from statistics import fmean

import torch

from snake.agent import DQNAgent, epsilon_at
from snake.checkpoint import Progress, load, save, save_checkpoint
from snake.config import Config
from snake.env import SnakeEnv
from snake.metrics import CsvLog, Window, mean
from snake.render import Renderer, WindowClosed
from snake.replay import ReplayBuffer

EPISODE_FIELDS = (
    "step",
    "episode",
    "score",
    "length",
    "outcome",
    "epsilon",
    "loss",
    "q",
)
EVAL_FIELDS = ("step", "episode", "mean_score", "max_score", "mean_length")


def run(cfg: Config) -> None:
    if not cfg.learn and cfg.checkpoint is None:
        raise SystemExit("Playing without learning needs --checkpoint.")

    device = _resolve_device(cfg.device)
    torch.manual_seed(cfg.seed)
    agent = DQNAgent(cfg, device)
    progress = Progress()
    if cfg.checkpoint is not None:
        checkpoint = load(cfg.checkpoint, device)
        agent.load_state_dict(checkpoint["agent"])
        progress = Progress(**checkpoint["progress"])
        print(
            f"Loaded {cfg.checkpoint} (step {progress.step:,}, episode "
            f"{progress.episode:,})"
        )

    renderer = Renderer(cfg.height, cfg.width) if cfg.gui else None
    try:
        if cfg.learn:
            _train(cfg, agent, progress, renderer)
        else:
            _play(cfg, agent, renderer)
    except (KeyboardInterrupt, WindowClosed):
        print("\nStopped.")
    finally:
        if renderer is not None:
            renderer.close()


def _train(
    cfg: Config, agent: DQNAgent, progress: Progress, renderer: Renderer | None
) -> None:
    """
    Train until total_steps (or max_episodes). Resuming continues in the checkpoint's
    directory.
    """
    run_dir = (
        cfg.checkpoint.parent
        if cfg.checkpoint is not None
        else _new_run_dir(cfg.runs_dir)
    )
    (run_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))
    episode_log = CsvLog(
        run_dir / "metrics.csv", EPISODE_FIELDS, max_step=progress.step
    )
    eval_log = CsvLog(run_dir / "eval.csv", EVAL_FIELDS, max_step=progress.step)

    buffer = ReplayBuffer(cfg.buffer_size, cfg.height, cfg.width, seed=cfg.seed + 2)
    replay_path = run_dir / "replay.pt"
    if cfg.checkpoint is not None and replay_path.exists():
        buffer.load_state_dict(load(replay_path))
        print(f"Loaded replay buffer ({len(buffer):,} transitions)")

    def save_latest() -> None:
        save_checkpoint(run_dir / "latest.pt", cfg, agent, progress)
        if cfg.save_replay:
            save(buffer.state_dict(), replay_path)

    env = _make_env(cfg, seed=cfg.seed)
    state = env.reset()

    episode_window, log_window = Window(), Window()
    log_time, log_step = time.perf_counter(), progress.step

    print(f"Training in {run_dir} on {agent.device}")

    try:
        while progress.step < cfg.total_steps and (
            cfg.max_episodes is None or progress.episode < cfg.max_episodes
        ):
            epsilon = epsilon_at(progress.step, cfg)
            action = agent.act(state, epsilon)
            next_state, reward, terminated, truncated = env.step(action)
            buffer.add(state, action, reward, next_state, terminated)
            state = next_state
            progress.step += 1

            if (
                len(buffer) >= cfg.learning_starts
                and progress.step % cfg.train_every == 0
            ):
                batch = buffer.sample(cfg.batch_size, agent.device)
                loss, q = agent.update(batch)
                episode_window.add(loss=loss, q=q)
                log_window.add(loss=loss, q=q)

            if renderer is not None:
                renderer.draw(
                    env,
                    (
                        f"Score {env.score}   Episode {progress.episode + 1}   ε "
                        f"{epsilon:.3f}"
                    ),
                    cfg.fps,
                )

            if terminated or truncated:
                progress.episode += 1
                updates = episode_window.pop()
                episode_log.write(
                    step=progress.step,
                    episode=progress.episode,
                    score=env.score,
                    length=env.steps,
                    outcome=_outcome(env, truncated),
                    epsilon=epsilon,
                    loss=mean(updates["loss"]),
                    q=mean(updates["q"]),
                )
                log_window.add(score=env.score, length=env.steps)
                state = env.reset()

            if progress.step % cfg.log_every == 0:
                now = time.perf_counter()
                window = log_window.pop()
                print(
                    f"step {progress.step:>10,} | episodes {progress.episode:>7,} | "
                    f"ε {epsilon:.3f} | score {_fmt(window['score'], '6.2f')} "
                    f"(max {max(window['score'], default=0):3.0f}) | "
                    f"length {_fmt(window['length'], '7.1f')} | "
                    f"loss {_fmt(window['loss'], '.4f')} | q {_fmt(window['q'], '6.3f')} "
                    f"| {(progress.step - log_step) / (now - log_time):5.0f} steps/s"
                )
                log_time, log_step = now, progress.step

            if progress.step % cfg.eval_every == 0:
                eval_start = time.perf_counter()
                scores, lengths = _evaluate(cfg, agent, renderer)
                mean_score = fmean(scores)
                eval_log.write(
                    step=progress.step,
                    episode=progress.episode,
                    mean_score=mean_score,
                    max_score=max(scores),
                    mean_length=fmean(lengths),
                )
                improved = mean_score > progress.best_eval
                progress.best_eval = max(progress.best_eval, mean_score)
                save_latest()
                if improved:
                    save_checkpoint(run_dir / "best.pt", cfg, agent, progress)
                print(
                    f"eval | step {progress.step:>10,} | mean score {mean_score:6.2f} "
                    f"| max {max(scores):3d} | mean length {fmean(lengths):7.1f}"
                    + (" | new best" if improved else "")
                )
                log_time += time.perf_counter() - eval_start
    finally:
        save_latest()
        print(f"Saved {run_dir / 'latest.pt'}")


def _play(cfg: Config, agent: DQNAgent, renderer: Renderer | None) -> None:
    """Exploit the policy without learning or writing files. Prints a line per episode."""
    env = _make_env(cfg, seed=cfg.seed)
    scores: list[int] = []

    def draw() -> None:
        if renderer is not None:
            renderer.draw(
                env, f"Score {env.score}   Episode {len(scores) + 1}", cfg.fps
            )

    try:
        while cfg.max_episodes is None or len(scores) < cfg.max_episodes:
            result = _run_episode(env, agent, cfg.play_epsilon, draw)
            scores.append(env.score)
            print(
                f"episode {len(scores):>5} | score {env.score:>3} | length "
                f"{env.steps:>6} | {result}"
            )
    finally:
        if scores:
            print(
                f"{len(scores)} episodes | mean score {fmean(scores):.2f} | max "
                f"{max(scores)}"
            )


def _evaluate(
    cfg: Config, agent: DQNAgent, renderer: Renderer | None
) -> tuple[list[int], list[int]]:
    """Greedy episodes on a separate environment, seeded the same way every time."""
    env = _make_env(cfg, seed=cfg.seed + 3)
    on_step = renderer.process_events if renderer is not None else None
    scores, lengths = [], []
    for _ in range(cfg.eval_episodes):
        _run_episode(env, agent, epsilon=0.0, on_step=on_step)
        scores.append(env.score)
        lengths.append(env.steps)
    return scores, lengths


def _run_episode(
    env: SnakeEnv, agent: DQNAgent, epsilon: float, on_step: Callable[[], None] | None
) -> str:
    """Play one episode without learning. Returns its outcome."""
    state = env.reset()
    while True:
        state, _, terminated, truncated = env.step(agent.act(state, epsilon))
        if on_step is not None:
            on_step()
        if terminated or truncated:
            return _outcome(env, truncated)


def _outcome(env: SnakeEnv, truncated: bool) -> str:
    return "starved" if truncated else "won" if env.won else "died"


def _make_env(cfg: Config, seed: int) -> SnakeEnv:
    return SnakeEnv(
        cfg.height,
        cfg.width,
        cfg.reward_food,
        cfg.reward_death,
        cfg.starvation_limit,
        seed,
    )


def _new_run_dir(root: Path) -> Path:
    path = root / datetime.now().strftime("%Y%m%d-%H%M%S")
    path.mkdir(parents=True)
    return path


def _resolve_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _fmt(values: list[float], spec: str) -> str:
    return format(fmean(values), spec) if values else "-"
