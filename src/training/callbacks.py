"""Trainer callbacks that persist compact JSONL telemetry."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class JsonlMetricsCallback:
    """Duck-typed Transformers callback; dependency-free at import time."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def on_log(self, args: Any, state: Any, control: Any, logs: dict[str, Any] | None = None, **_: Any) -> None:
        if logs:
            payload = {"step": state.global_step, **logs}
            with self.path.open("a") as handle:
                handle.write(json.dumps(payload) + "\n")
