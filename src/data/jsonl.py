"""Streaming dataset I/O shared by data preparation stages."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TypeVar

from pydantic import BaseModel

Row = TypeVar("Row", bound=BaseModel)


def read_rows(path: Path, schema: type[Row]) -> Iterator[Row]:
    with path.open(encoding="utf-8") as source:
        for line in source:
            if line.strip():
                yield schema.model_validate_json(line)


def write_rows(path: Path, rows: Iterable[BaseModel]) -> int:
    """Publish only after all rows validate and serialize, even for in-place rebuilds."""
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    staging = None
    try:
        with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as stream:
            staging = Path(stream.name)
            for row in rows:
                stream.write(row.model_dump_json() + "\n")
                count += 1
        if not count:
            raise ValueError("Refusing to publish an empty dataset")
        staging.replace(path)
        return count
    finally:
        if staging is not None:
            staging.unlink(missing_ok=True)
