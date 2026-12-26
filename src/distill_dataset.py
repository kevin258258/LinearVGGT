"""Unlabeled multi-view RGB sequence dataset for VGGT self-distillation.

Loads pre-resized 518x392 JPEG frames from data/distill_compact/manifest.json.
Supports multi-stride window sampling and random view permutation so that the
linearized global attention learns view-order invariance and wide-baseline
generalization without ever touching Part-A evaluation scenes (R2 compliant).
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class MultiViewDistillDataset(Dataset):
    """Samples N-view RGB clips ([N, 3, H, W] in [0, 1]) from unlabeled scenes."""

    def __init__(
        self,
        data_root: str | Path,
        split: str = "train",
        num_views: int = 12,
        view_choices: tuple[int, ...] | None = None,
        samples_per_epoch: int = 4000,
        strides: tuple[int, ...] = (1, 2, 3, 5, 8),
        random_reverse_prob: float = 0.3,
        random_shuffle_prob: float = 0.2,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.data_root = Path(data_root)
        self.split = split
        self.num_views = num_views
        self.view_choices = tuple(view_choices) if (view_choices and split == "train") else None
        self.samples_per_epoch = samples_per_epoch
        self.strides = strides
        self.random_reverse_prob = random_reverse_prob if split == "train" else 0.0
        self.random_shuffle_prob = random_shuffle_prob if split == "train" else 0.0
        self.seed = seed

        manifest_path = self.data_root / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Distillation manifest not found: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        self.scenes: list[dict] = []
        for s in manifest["scenes"]:
            if s["split"] != split:
                continue
            scene_dir = self.data_root / s["dir"]
            files = sorted(scene_dir.glob("*.jpg"))
            if len(files) >= num_views:
                self.scenes.append({
                    "name": s["name"],
                    "files": files,
                    "weight": min(len(files), 300),  # cap weight so small scenes still contribute
                })

        if not self.scenes:
            raise RuntimeError(f"No valid scenes found for split={split!r} with num_views={num_views}")

        weights = np.array([s["weight"] for s in self.scenes], dtype=np.float64)
        self.scene_probs = weights / weights.sum()

        # Precompute deterministic validation clips for reproducible val metrics
        self.val_clips: list[tuple[int, list[int]]] = []
        if split != "train":
            rng = random.Random(seed)
            for _ in range(samples_per_epoch):
                s_idx = int(rng.randrange(len(self.scenes)))
                n_total = len(self.scenes[s_idx]["files"])
                max_stride = max(1, (n_total - 1) // max(1, num_views - 1))
                valid_strides = [st for st in strides if st <= max_stride] or [1]
                st = rng.choice(valid_strides)
                span = (num_views - 1) * st
                start = rng.randint(0, max(0, n_total - 1 - span))
                idxs = [start + k * st for k in range(num_views)]
                self.val_clips.append((s_idx, idxs))

    def __len__(self) -> int:
        return self.samples_per_epoch

    @staticmethod
    def _load_image_tensor(path: Path) -> torch.Tensor:
        with Image.open(path) as im:
            arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
        # [H, W, 3] -> [3, H, W]
        return torch.from_numpy(arr).permute(2, 0, 1).contiguous()

    def __getitem__(self, index: int) -> torch.Tensor:
        if self.split != "train":
            s_idx, idxs = self.val_clips[index]
        else:
            s_idx = int(np.random.choice(len(self.scenes), p=self.scene_probs))
            n_total = len(self.scenes[s_idx]["files"])
            if self.view_choices is not None:
                valid_nv = [nv for nv in self.view_choices if nv <= n_total]
                nv = random.choice(valid_nv) if valid_nv else min(self.num_views, n_total)
            else:
                nv = self.num_views
            max_stride = max(1, (n_total - 1) // max(1, nv - 1))
            valid_strides = [st for st in self.strides if st <= max_stride] or [1]
            st = random.choice(valid_strides)
            span = (nv - 1) * st
            start = random.randint(0, max(0, n_total - 1 - span))
            idxs = [start + k * st for k in range(nv)]

            if random.random() < self.random_reverse_prob:
                idxs = idxs[::-1]
            if random.random() < self.random_shuffle_prob:
                # Keep frame 0 as anchor half the time, or fully permute
                if random.random() < 0.5:
                    rest = idxs[1:]
                    random.shuffle(rest)
                    idxs = [idxs[0]] + rest
                else:
                    random.shuffle(idxs)

        files = self.scenes[s_idx]["files"]
        imgs = [self._load_image_tensor(files[i]) for i in idxs]
        return torch.stack(imgs, dim=0)  # [N, 3, H, W]
