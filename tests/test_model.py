import pytest
import torch
from torch import Tensor

from snake.env import (
    DELTAS,
    DOWN,
    FOOD,
    LEFT,
    RIGHT,
    TAIL,
    UP,
    SnakeEnv,
    State,
)
from snake.model import QNetwork, egocentric_view, view_offsets, view_size
from snake.replay import ReplayBuffer

H, W = 6, 8
S = view_size(H, W)
C = S // 2  # view index of the head
INSIDE, BODY_CH, TAIL_CH, FOOD_CH = range(4)


def _view_of(grid: Tensor, head: tuple[int, int], direction: int) -> Tensor:
    state = State(grid, torch.tensor(head), torch.tensor(direction)).unsqueeze(0)
    return egocentric_view(state, view_offsets(S))[0]  # [4, S, S]


@pytest.mark.parametrize("direction", range(4))
def test_ahead_is_up_and_right_is_right(direction: int) -> None:
    head = (3, 4)
    ahead, right = DELTAS[direction], DELTAS[(direction + 1) % 4]
    grid = torch.zeros((H, W), dtype=torch.uint8)  # [H, W]
    grid[head[0] + ahead[0], head[1] + ahead[1]] = FOOD
    grid[head[0] + right[0], head[1] + right[1]] = TAIL
    view = _view_of(grid, head, direction)
    assert view[FOOD_CH, C - 1, C] == 1
    assert view[TAIL_CH, C, C + 1] == 1
    assert view[FOOD_CH].sum() == 1
    assert view[TAIL_CH].sum() == 1


@pytest.mark.parametrize("direction", range(4))
@pytest.mark.parametrize("head", [(0, 0), (5, 7), (2, 3)])
def test_whole_board_is_visible(head: tuple[int, int], direction: int) -> None:
    view = _view_of(torch.zeros((H, W), dtype=torch.uint8), head, direction)
    assert view[INSIDE].sum() == H * W


@pytest.mark.parametrize(
    ("head", "direction"),
    [((3, W - 1), RIGHT), ((H - 1, 4), DOWN), ((3, 0), LEFT), ((0, 4), UP)],
)
def test_wall_ahead_is_outside(head: tuple[int, int], direction: int) -> None:
    view = _view_of(torch.zeros((H, W), dtype=torch.uint8), head, direction)
    assert view[INSIDE, C, C] == 1
    assert view[INSIDE, C - 1, C] == 0


def test_neck_is_always_behind_head() -> None:
    env = SnakeEnv(H, W, 1.0, -1.0, 100, seed=0)
    env.reset()
    for action in (
        1,
        1,
        1,
        0,
    ):  # turn right three times, then straight: visits every heading
        state, _, terminated, _ = env.step(action)
        assert not terminated
        view = egocentric_view(state.unsqueeze(0), view_offsets(S))[0]  # [4, S, S]
        assert view[BODY_CH, C + 1, C] == 1


def test_q_network_output_shape() -> None:
    env = SnakeEnv(H, W, 1.0, -1.0, 100, seed=0)
    states = [env.reset(), env.step(0)[0]]
    batch = State(
        *(torch.stack(field) for field in zip(*states, strict=True))
    )  # grid [2, H, W]
    net = QNetwork(H, W, conv_channels=(8, 8), reduce_channels=4, hidden_size=16)
    assert net(batch).shape == (2, 3)


def test_replay_round_trip() -> None:
    env = SnakeEnv(H, W, 1.0, -1.0, 100, seed=0)
    buffer = ReplayBuffer(capacity=8, height=H, width=W, seed=0)
    state = env.reset()
    for _ in range(3):
        next_state, reward, terminated, _ = env.step(0)
        buffer.add(state, 0, reward, next_state, terminated)
        state = next_state

    restored = ReplayBuffer(capacity=8, height=H, width=W, seed=0)
    restored.load_state_dict(buffer.state_dict())
    assert len(restored) == 3
    for key, value in buffer.data.items():
        assert torch.equal(restored.data[key], value)
    batch = restored.sample(5, torch.device("cpu"))
    assert batch.state.grid.shape == (5, H, W)
    assert batch.action.shape == (5,)
