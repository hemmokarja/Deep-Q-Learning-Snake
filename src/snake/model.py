import torch
from torch import Tensor, nn

from snake.env import BODY, EMPTY, FOOD, N_ACTIONS, TAIL, State

N_CHANNELS = 4  # in-board, body, tail, food

# ROTATIONS[d] maps an egocentric offset (dy, dx) to a world (row, col) offset for
# heading d. In the egocentric frame the snake faces up: dy < 0 is ahead and dx > 0 is
# to its right.
ROTATIONS = torch.tensor(
    [
        [[0, 1], [-1, 0]],  # RIGHT: ahead (-1, 0) -> (0, 1), right (0, 1) -> (1, 0)
        [[-1, 0], [0, -1]],  # DOWN: ahead -> (1, 0), right -> (0, -1)
        [[0, -1], [1, 0]],  # LEFT: ahead -> (0, -1), right -> (-1, 0)
        [[1, 0], [0, 1]],  # UP: identity
    ]
)  # [4, 2, 2]


def view_size(height: int, width: int) -> int:
    """
    Side of the square view. Large enough that the whole board is visible from any
    head position.
    """
    return 2 * max(height, width) - 1


def view_offsets(size: int) -> Tensor:
    """World offset from the head of every view cell, for each heading."""
    r = torch.arange(size) - size // 2  # [S]
    ego = torch.stack(torch.meshgrid(r, r, indexing="ij"), dim=-1)  # [S, S, 2] (dy, dx)
    return (ROTATIONS[:, None, None] * ego[None, :, :, None, :]).sum(-1)  # [4, S, S, 2]


def egocentric_view(state: State, offsets: Tensor) -> Tensor:
    """Rotate and translate the board so that the head is at the center, facing up.

    Channels: in-board (1 inside the board, 0 outside), body, tail, food. "In-board"
    rather than "wall" makes zero padding of the convolutions read as wall. The head is
    always at the center, so it needs no channel.
    """
    height, width = state.grid.shape[-2:]
    world = state.head[:, None, None, :] + offsets[state.direction]  # [B, S, S, 2]
    rows, cols = world.unbind(-1)  # [B, S, S] each
    inside = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)  # [B, S, S]
    flat = rows.clamp(0, height - 1) * width + cols.clamp(0, width - 1)  # [B, S, S]
    cells = state.grid.flatten(1).gather(1, flat.flatten(1)).view_as(flat)  # [B, S, S]
    cells = cells.masked_fill(~inside, EMPTY)  # [B, S, S]
    return torch.stack(
        [inside, cells == BODY, cells == TAIL, cells == FOOD], dim=1
    ).float()  # [B, 4, S, S]


class QNetwork(nn.Module):
    """
    3x3 convolutions (stride 1, no pooling), a 1x1 reduction, then an MLP over the
    flattened view.
    """

    offsets: Tensor

    def __init__(
        self,
        height: int,
        width: int,
        conv_channels: tuple[int, ...],
        reduce_channels: int,
        hidden_size: int,
    ) -> None:
        super().__init__()
        size = view_size(height, width)

        # [4, S, S, 2]
        self.register_buffer("offsets", view_offsets(size), persistent=False)

        layers: list[nn.Module] = []
        in_channels = N_CHANNELS
        for out_channels in conv_channels:
            layers += [
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
                nn.ReLU(),
            ]
            in_channels = out_channels

        layers += [
            nn.Conv2d(in_channels, reduce_channels, kernel_size=1),
            nn.ReLU(),
            nn.Flatten(),
        ]
        self.features = nn.Sequential(*layers)

        self.q_values = nn.Sequential(
            nn.Linear(reduce_channels * size * size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, N_ACTIONS),
        )

    def forward(self, state: State) -> Tensor:
        x = egocentric_view(state, self.offsets)  # [B, C, S, S]
        x = self.features(x)  # [B, R * S * S]
        return self.q_values(x)  # [B, A]
