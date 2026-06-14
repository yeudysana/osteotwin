from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

import torch


def save_checkpoint(
    path: str,
    state_dict: dict[str, torch.Tensor],
    seed: int,
    extra: dict[str, Any] | None = None,
) -> None:
    payload: dict[str, Any] = {"model": state_dict, "seed": seed, "extra": extra or {}}
    directory = Path(path).parent
    directory.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(delete=False, dir=str(directory))
    temporary = handle.name
    handle.close()
    torch.save(payload, temporary)
    os.replace(temporary, path)


def load_checkpoint(path: str) -> dict[str, Any]:
    loaded: dict[str, Any] = torch.load(path, map_location="cpu", weights_only=False)
    return loaded
