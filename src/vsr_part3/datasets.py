from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from vsr_part1.io_utils import (
    find_sequence_dirs,
    read_nonempty_lines,
    resolve_sequences_root,
    list_images,
    load_frame,
)


def _to_tensor(frame: np.ndarray) -> torch.Tensor:
    contiguous = np.ascontiguousarray(frame.transpose(2, 0, 1))
    return torch.from_numpy(contiguous).float() / 255.0


@dataclass(frozen=True)
class SequenceTriplet:
    relative: Path
    gt_dir: Path
    base_dir: Path
    gen_dir: Path


def _collect_sequence_relatives(root: Path, sequence_list_file: str | Path | None) -> list[Path]:
    sequences_root = resolve_sequences_root(root)
    if sequence_list_file is not None:
        return [Path(item) for item in read_nonempty_lines(sequence_list_file)]
    return [path.relative_to(sequences_root) for path in find_sequence_dirs(sequences_root)]


def _matched_frame_names(gt_dir: Path, base_dir: Path, gen_dir: Path) -> list[str]:
    gt_names = {path.name for path in list_images(gt_dir)}
    base_names = {path.name for path in list_images(base_dir)}
    gen_names = {path.name for path in list_images(gen_dir)}
    names = sorted(gt_names & base_names & gen_names)
    if not names:
        raise FileNotFoundError(f"No common frames found for {gt_dir}.")
    return names


class FusionSequenceDataset(Dataset[dict[str, torch.Tensor | str]]):
    def __init__(
        self,
        gt_root: str | Path,
        base_root: str | Path,
        gen_root: str | Path,
        sequence_list_file: str | Path | None = None,
        crop_size: int | None = None,
        augment: bool = True,
        max_sequences: int | None = None,
        seed: int = 42,
    ) -> None:
        self.gt_root = Path(gt_root)
        self.base_root = Path(base_root)
        self.gen_root = Path(gen_root)
        self.gt_sequences_root = resolve_sequences_root(self.gt_root)
        self.base_sequences_root = resolve_sequences_root(self.base_root)
        self.gen_sequences_root = resolve_sequences_root(self.gen_root)
        self.crop_size = crop_size
        self.augment = augment
        self.seed = seed

        relatives = _collect_sequence_relatives(self.gt_root, sequence_list_file)
        if max_sequences is not None:
            relatives = relatives[:max_sequences]

        records: list[SequenceTriplet] = []
        missing: list[str] = []
        for relative in relatives:
            gt_dir = self.gt_sequences_root / relative
            base_dir = self.base_sequences_root / relative
            gen_dir = self.gen_sequences_root / relative
            if not gt_dir.is_dir() or not base_dir.is_dir() or not gen_dir.is_dir():
                missing.append(relative.as_posix())
                continue
            records.append(SequenceTriplet(relative=relative, gt_dir=gt_dir, base_dir=base_dir, gen_dir=gen_dir))

        if not records:
            raise FileNotFoundError("No valid fusion training sequences were found.")
        if missing:
            preview = ", ".join(missing[:5])
            print(f"[FusionSequenceDataset] skipped {len(missing)} missing sequences; examples: {preview}", flush=True)

        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def _crop_params(self, height: int, width: int, rng: random.Random) -> tuple[int, int, int, int]:
        if self.crop_size is None:
            return 0, height, 0, width
        if height < self.crop_size or width < self.crop_size:
            raise ValueError(
                f"Crop size {self.crop_size} is larger than frame size {width}x{height}."
            )
        if self.augment:
            top = rng.randint(0, height - self.crop_size)
            left = rng.randint(0, width - self.crop_size)
        else:
            top = (height - self.crop_size) // 2
            left = (width - self.crop_size) // 2
        return top, top + self.crop_size, left, left + self.crop_size

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        record = self.records[index]
        rng = random.Random(self.seed + index)
        frame_names = _matched_frame_names(record.gt_dir, record.base_dir, record.gen_dir)

        gt_frames = [load_frame(record.gt_dir / name) for name in frame_names]
        base_frames = [load_frame(record.base_dir / name) for name in frame_names]
        gen_frames = [load_frame(record.gen_dir / name) for name in frame_names]

        height, width = gt_frames[0].shape[:2]
        top, bottom, left, right = self._crop_params(height, width, rng)
        flip_vertical = self.augment and rng.random() < 0.5
        flip_horizontal = self.augment and rng.random() < 0.5

        def process(frames: list[np.ndarray]) -> torch.Tensor:
            processed = [frame[top:bottom, left:right] for frame in frames]
            if flip_vertical:
                processed = [np.flip(frame, axis=0).copy() for frame in processed]
            if flip_horizontal:
                processed = [np.flip(frame, axis=1).copy() for frame in processed]
            return torch.stack([_to_tensor(frame) for frame in processed], dim=0)

        return {
            "gt": process(gt_frames),
            "base": process(base_frames),
            "gen": process(gen_frames),
            "sequence": record.relative.as_posix(),
        }
