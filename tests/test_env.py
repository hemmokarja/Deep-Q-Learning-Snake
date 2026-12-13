import torch

from snake.env import (
    BODY,
    FOOD,
    HEAD,
    LEFT,
    RIGHT,
    STRAIGHT,
    TAIL,
    TURN_LEFT,
    UP,
    SnakeEnv,
)


def _make_env(height: int = 6, width: int = 8, starvation_limit: int = 100) -> SnakeEnv:
    return SnakeEnv(
        height,
        width,
        reward_food=1.0,
        reward_death=-1.0,
        starvation_limit=starvation_limit,
        seed=0,
    )


def _counts(env: SnakeEnv) -> dict[int, int]:
    return {code: int((env.grid == code).sum()) for code in (BODY, TAIL, FOOD, HEAD)}


def test_reset() -> None:
    env = _make_env()
    state = env.reset()
    assert state.grid.shape == (6, 8)
    assert state.head.tolist() == [3, 4]
    assert int(state.direction) == RIGHT
    assert _counts(env) == {BODY: 1, TAIL: 1, FOOD: 1, HEAD: 1}


def test_state_is_a_copy() -> None:
    env = _make_env()
    state = env.reset()
    before = state.grid.clone()
    env.step(STRAIGHT)
    assert torch.equal(state.grid, before)


def test_wall_kills() -> None:
    env = _make_env()
    env._load([(0, 2), (1, 2), (2, 2)], UP, food=(5, 5))
    _, reward, terminated, truncated = env.step(STRAIGHT)
    assert (reward, terminated, truncated) == (-1.0, True, False)


def test_body_kills() -> None:
    env = _make_env()
    env._load([(1, 1), (1, 2), (2, 2), (2, 1), (2, 0)], LEFT, food=(5, 5))
    _, reward, terminated, _ = env.step(TURN_LEFT)  # down into (2, 1): body, not tail
    assert (reward, terminated) == (-1.0, True)


def test_moving_into_tail_is_legal() -> None:
    env = _make_env()
    env._load([(1, 1), (1, 2), (2, 2), (2, 1)], LEFT, food=(5, 5))
    state, reward, terminated, _ = env.step(
        TURN_LEFT
    )  # down into (2, 1): the tail, which moves away
    assert (reward, terminated) == (0.0, False)
    assert state.head.tolist() == [2, 1]
    assert env.grid[2, 1] == HEAD
    assert env.grid[2, 2] == TAIL
    assert _counts(env) == {BODY: 2, TAIL: 1, FOOD: 1, HEAD: 1}


def test_eating_grows() -> None:
    env = _make_env()
    env._load([(3, 3), (3, 2), (3, 1)], RIGHT, food=(3, 4))
    _, reward, terminated, _ = env.step(STRAIGHT)
    assert (reward, terminated, env.score, len(env.body)) == (1.0, False, 1, 4)
    assert env.grid[3, 1] == TAIL
    assert _counts(env) == {BODY: 2, TAIL: 1, FOOD: 1, HEAD: 1}


def test_starvation_truncates() -> None:
    env = _make_env(starvation_limit=3)
    env._load([(3, 3), (3, 2), (3, 1)], RIGHT, food=(0, 0))
    flags = [env.step(STRAIGHT)[2:] for _ in range(3)]
    assert flags == [(False, False), (False, False), (False, True)]


def test_filling_the_board_wins() -> None:
    env = _make_env(height=1, width=4)
    env._load([(0, 2), (0, 1), (0, 0)], RIGHT, food=(0, 3))
    _, reward, terminated, _ = env.step(STRAIGHT)
    assert (reward, terminated, env.won) == (1.0, True, True)
