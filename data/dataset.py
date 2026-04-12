from __future__ import annotations

import json
import os
import zlib
from pathlib import Path

import numpy as np

from core.config import DatasetConfig


class DatasetWriter:
    def __init__(self, config: DatasetConfig):
        self.config = config
        self.config.dataset_dir.mkdir(parents=True, exist_ok=True)
        self.buffer: list[dict] = []
        self.file_index = self._next_file_index()

    def _next_file_index(self) -> int:
        files = sorted(self.config.dataset_dir.glob("dataset_*.npz"))
        if not files:
            return 0
        return max(int(file.stem.split("_")[-1]) for file in files) + 1

    def add(self, transition: dict) -> None:
        self.buffer.append(transition)
        if len(self.buffer) >= self.config.chunk_size:
            self.flush()

    def flush(self) -> None:
        if not self.buffer:
            return
        arrays = {
            "states": np.stack([item["state"] for item in self.buffer]).astype(np.float32),
            "actions": np.asarray([item["action"] for item in self.buffer], dtype=np.int64),
            "rewards": np.asarray([item["reward"] for item in self.buffer], dtype=np.float32),
            "next_states": np.stack([item["next_state"] for item in self.buffer]).astype(np.float32),
            "dones": np.asarray([item["done"] for item in self.buffer], dtype=np.bool_),
            "legal_action_masks": np.stack([item["legal_action_mask"] for item in self.buffer]).astype(np.bool_),
            "next_legal_action_masks": np.stack(
                [item["next_legal_action_mask"] for item in self.buffer]
            ).astype(np.bool_),
            "value_signs": np.asarray([item["value_sign"] for item in self.buffer], dtype=np.float32),
        }
        metadata = {
            "board_size": self.config.game.board_size,
            "win_length": self.config.game.win_length,
            "augment": self.config.augment,
            "write_compressed": self.config.write_compressed,
        }
        arrays["metadata"] = np.asarray(json.dumps(metadata))
        path = self.config.dataset_dir / f"dataset_{self.file_index:04d}.npz"
        temp_path = path.with_suffix(path.suffix + ".tmp")
        saver = np.savez_compressed if self.config.write_compressed else np.savez
        with open(temp_path, "wb") as handle:
            saver(handle, **arrays)
        try:
            with np.load(temp_path) as data:
                _ = data["states"].shape
                _ = data["next_states"].shape
                _ = data["actions"].shape
        except Exception:
            if temp_path.exists():
                temp_path.unlink()
            raise
        os.replace(temp_path, path)
        self.file_index += 1
        self.buffer.clear()


def load_dataset_files(dataset_dir: Path) -> list[Path]:
    return sorted(dataset_dir.glob("dataset_*.npz"))


def iter_dataset_batches(
    dataset_dir: Path,
    batch_size: int,
    rng: np.random.Generator | None = None,
    include_source: bool = False,
):
    rng = rng or np.random.default_rng()
    for file_path in load_dataset_files(dataset_dir):
        try:
            with np.load(file_path) as data:
                indices = np.arange(len(data["actions"]))
                rng.shuffle(indices)
                for start in range(0, len(indices), batch_size):
                    batch_idx = indices[start : start + batch_size]
                    batch = {
                        "states": data["states"][batch_idx],
                        "actions": data["actions"][batch_idx],
                        "rewards": data["rewards"][batch_idx],
                        "next_states": data["next_states"][batch_idx],
                        "dones": data["dones"][batch_idx],
                        "legal_action_masks": data["legal_action_masks"][batch_idx],
                        "next_legal_action_masks": data["next_legal_action_masks"][batch_idx],
                        "value_signs": data["value_signs"][batch_idx],
                    }
                    if include_source:
                        batch["source_file"] = file_path.name
                        batch["batch_start"] = int(start)
                    yield batch
        except (OSError, ValueError, KeyError, EOFError, zlib.error) as exc:
            raise RuntimeError(
                f"Failed to read dataset file '{file_path}'. The file is likely corrupted or incomplete. "
                "Remove/regenerate this file and rerun training."
            ) from exc
