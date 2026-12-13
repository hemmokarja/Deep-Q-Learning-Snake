"""Metric logging to CSV files. Plotting is done afterwards by scripts/plot_run.py."""

import csv
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from statistics import fmean


class CsvLog:
    """CSV file with a fixed header, appended one row at a time.

    An existing file (a resumed run) keeps only rows up to max_step, so that it matches
    the checkpoint being resumed.
    """

    def __init__(self, path: Path, fields: Sequence[str], max_step: int) -> None:
        self.path = path
        self.fields = fields
        rows = []
        if path.exists():
            with path.open(newline="") as f:
                rows = [
                    row for row in csv.DictReader(f) if int(row["step"]) <= max_step
                ]
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fields)
            writer.writeheader()
            writer.writerows(rows)

    def write(self, **row: float | str | None) -> None:
        formatted = {
            key: f"{value:.6g}" if isinstance(value, float) else value
            for key, value in row.items()
        }
        with self.path.open("a", newline="") as f:
            csv.DictWriter(f, self.fields).writerow(formatted)


class Window:
    """Collects values until popped, e.g. all losses within one episode."""

    def __init__(self) -> None:
        self._values: defaultdict[str, list[float]] = defaultdict(list)

    def add(self, **values: float) -> None:
        for key, value in values.items():
            self._values[key].append(value)

    def pop(self) -> defaultdict[str, list[float]]:
        values, self._values = self._values, defaultdict(list)
        return values


def mean(values: list[float]) -> float | None:
    return fmean(values) if values else None
