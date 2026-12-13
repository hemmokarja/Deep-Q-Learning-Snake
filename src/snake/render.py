import os
from collections.abc import Sequence

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import pygame

from snake.env import Cell, SnakeEnv

CELL_SIZE = 20

# Nokia palette
BACKGROUND = (150, 190, 90)
OUTLINE = (0, 0, 0)
FILL = (45, 45, 45)
FOOD = (0, 0, 0)
TEXT = (0, 0, 0)


class WindowClosed(Exception):
    """Raised when the user closes the window."""


def draw_frame(
    surface: pygame.Surface,
    font: pygame.font.Font,
    body: Sequence[Cell],
    food: Cell,
    caption: str,
) -> None:
    """Draw the board onto a surface (a window or an offscreen image)."""
    surface.fill(BACKGROUND)
    for row, col in body:
        x, y = col * CELL_SIZE, row * CELL_SIZE
        pygame.draw.rect(surface, OUTLINE, (x, y, CELL_SIZE, CELL_SIZE))
        pygame.draw.rect(surface, FILL, (x + 4, y + 4, CELL_SIZE - 8, CELL_SIZE - 8))
    food_row, food_col = food
    pygame.draw.rect(
        surface,
        FOOD,
        (food_col * CELL_SIZE, food_row * CELL_SIZE, CELL_SIZE, CELL_SIZE),
    )
    surface.blit(font.render(caption, True, TEXT), (4, 2))


class Renderer:
    def __init__(self, height: int, width: int) -> None:
        pygame.init()
        self.display = pygame.display.set_mode((width * CELL_SIZE, height * CELL_SIZE))
        pygame.display.set_caption("Snake")
        self.font = pygame.font.SysFont("arial", 20)
        self.clock = pygame.time.Clock()

    def process_events(self) -> None:
        """Keep the window responsive. Call regularly even when not drawing."""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                raise WindowClosed

    def draw(self, env: SnakeEnv, caption: str, fps: int) -> None:
        """
        Draw the current frame, then wait so that frames come at most fps per second
        (0 = no wait).
        """
        self.process_events()
        draw_frame(self.display, self.font, env.body, env.food, caption)
        pygame.display.flip()
        self.clock.tick(fps)

    def close(self) -> None:
        pygame.quit()
