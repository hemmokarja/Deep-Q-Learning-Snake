from collections import deque
from typing import NamedTuple

import torch
from torch import Tensor

# Cell codes in the grid
EMPTY, BODY, TAIL, FOOD, HEAD = 0, 1, 2, 3, 4

# Headings in clockwise order. DELTAS[d] is the (row, col) step of heading d.
RIGHT, DOWN, LEFT, UP = 0, 1, 2, 3
DELTAS = ((0, 1), (1, 0), (0, -1), (-1, 0))

# Actions are relative to the heading. TURNS[a] is the change in clockwise heading index.
STRAIGHT, TURN_RIGHT, TURN_LEFT = 0, 1, 2
TURNS = (0, 1, -1)
N_ACTIONS = len(TURNS)

Cell = tuple[int, int]


class State(NamedTuple):
    """
    World-frame game state. All fields share the same optional leading batch dimensions.
    """

    grid: Tensor  # [..., H, W] uint8 cell codes
    head: Tensor  # [..., 2] int64 (row, col)
    direction: Tensor  # [...] int64 heading

    def to(self, device: torch.device | str) -> "State":
        return State(*(t.to(device) for t in self))

    def unsqueeze(self, dim: int) -> "State":
        return State(*(t.unsqueeze(dim) for t in self))


class SnakeEnv:
    """Snake on a height x width grid.

    Eating gives reward_food, hitting a wall or the body gives reward_death, any other
    step 0. The episode terminates on death or when the snake fills the board (a win),
    and is truncated after starvation_limit steps without food.
    """

    def __init__(
        self,
        height: int,
        width: int,
        reward_food: float,
        reward_death: float,
        starvation_limit: int,
        seed: int,
    ) -> None:
        self.height = height
        self.width = width
        self.reward_food = reward_food
        self.reward_death = reward_death
        self.starvation_limit = starvation_limit
        self.generator = torch.Generator().manual_seed(seed)

        self.grid = torch.zeros((height, width), dtype=torch.uint8)  # [H, W]
        self.body: deque[Cell] = deque()  # head first
        self.direction = RIGHT
        self.food: Cell = (0, 0)
        self.score = 0
        self.steps = 0
        self.steps_since_food = 0

    @property
    def won(self) -> bool:
        return len(self.body) == self.height * self.width

    def reset(self) -> State:
        row, col = self.height // 2, self.width // 2
        self._load(
            body=[(row, col), (row, col - 1), (row, col - 2)],
            direction=RIGHT,
            food=None,
        )
        return self.state()

    def state(self) -> State:
        """
        A copy of the current state. The grid is cloned because step() mutates it
        in place.
        """
        return State(
            grid=self.grid.clone(),  # [H, W]
            head=torch.tensor(self.body[0]),  # [2]
            direction=torch.tensor(self.direction),  # []
        )

    def step(self, action: int) -> tuple[State, float, bool, bool]:
        """Advance one step. Returns (next state, reward, terminated, truncated)."""
        self.direction = (self.direction + TURNS[action]) % 4
        d_row, d_col = DELTAS[self.direction]
        head_row, head_col = self.body[0]
        new_head = (head_row + d_row, head_col + d_col)
        self.steps += 1

        # The tail is not an obstacle: it moves away in this same step. (When eating it
        # stays, but then the head is on the food, not on the tail.)
        inside_grid = (0 <= new_head[0] < self.height) and (
            0 <= new_head[1] < self.width
        )
        if not inside_grid or self.grid[new_head] == BODY:
            return self.state(), self.reward_death, True, False

        ate_food = new_head == self.food
        if not ate_food:
            self.grid[self.body.pop()] = EMPTY
            self.grid[self.body[-1]] = TAIL

        self.grid[self.body[0]] = BODY
        self.grid[new_head] = HEAD
        self.body.appendleft(new_head)

        if ate_food:
            self.score += 1
            self.steps_since_food = 0
            board_full = not self._place_food()
            return self.state(), self.reward_food, board_full, False

        self.steps_since_food += 1
        return self.state(), 0.0, False, self.steps_since_food >= self.starvation_limit

    def _load(self, body: list[Cell], direction: int, food: Cell | None = None) -> None:
        """
        Set up a snake (head first) and rebuild the grid. Food is placed at random
        unless given.
        """
        self.body = deque(body)
        self.direction = direction
        self.score = self.steps = self.steps_since_food = 0
        self.grid.zero_()
        for cell in body:
            self.grid[cell] = BODY
        self.grid[body[0]] = HEAD
        self.grid[body[-1]] = TAIL
        if food is None:
            self._place_food()
        else:
            self.food = food
            self.grid[food] = FOOD

    def _place_food(self) -> bool:
        """Put food on a random empty cell. Returns False if there is none."""
        free = (self.grid.flatten() == EMPTY).nonzero().squeeze(1)  # [F]
        if len(free) == 0:
            return False
        index = int(free[torch.randint(len(free), (), generator=self.generator)])
        self.food = divmod(index, self.width)
        self.grid[self.food] = FOOD
        return True
