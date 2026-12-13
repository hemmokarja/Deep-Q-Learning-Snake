"""Command line entry point: uv run python -m snake --help"""

from snake.config import parse_config
from snake.runner import run


def main() -> None:
    run(parse_config())


if __name__ == "__main__":
    main()
