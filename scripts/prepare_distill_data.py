#!/usr/bin/env python3
"""Prepare compact, R2-compliant unlabeled multi-view distillation dataset.

Extracts RGB-only frames directly from archives in data/distill_raw/ (and
third_party/vggt/examples/), resizes/center-crops to VGGT's native 518x392
(4:3, multiples of 14), and writes JPEG sequences + manifest.json into
data/distill_compact/.

Strictly disjoint from all 5 Part-A evaluation scenes:
  - TUM fr1_desk, fr3_long_office_household, fr3_walking_xyz,
    fr3_structure_notexture_near
  - 7-Scenes heads/seq-01
"""

from __future__ import annotations

import io
import json
import shutil
import subprocess
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = REPO_ROOT / "data" / "distill_raw"
EXAMPLES_DIR = REPO_ROOT / "third_party" / "vggt" / "examples"
OUT_DIR = REPO_ROOT / "data" / "distill_compact"

TARGET_W, TARGET_H = 518, 392
JPEG_QUALITY = 92

FORBIDDEN_EVAL_TOKENS = (
    "freiburg1_desk",
    "fr1_desk",
    "long_office",
    "walking_xyz",
    "notexture",
    "heads",
)

VAL_SCENES = {"freiburg3_cabinet", "stairs_seq-06", "ex_room"}


def center_crop_resize(img: Image.Image, target_w: int = TARGET_W, target_h: int = TARGET_H) -> Image.Image:
    img = img.convert("RGB")
    w, h = img.size
    target_ratio = target_w / target_h
    cur_ratio = w / h
    if abs(cur_ratio - target_ratio) > 1e-3:
        if cur_ratio > target_ratio:
            new_w = int(round(h * target_ratio))
            left = (w - new_w) // 2
            img = img.crop((left, 0, left + new_w, h))
        else:
            new_h = int(round(w / target_ratio))
            top = (h - new_h) // 2
            img = img.crop((0, top, w, top + new_h))
    if img.size != (target_w, target_h):
        img = img.resize((target_w, target_h), Image.Resampling.BICUBIC)
    return img


def assert_not_eval_scene(name: str) -> None:
    low = name.lower()
    for bad in FORBIDDEN_EVAL_TOKENS:
        if bad in low:
            raise RuntimeError(f"R2 VIOLATION: forbidden eval scene token '{bad}' found in '{name}'")


def save_jpg_from_bytes(args: tuple[bytes, Path]) -> None:
    raw_bytes, dst_path = args
    with Image.open(io.BytesIO(raw_bytes)) as im:
        out = center_crop_resize(im)
        out.save(dst_path, format="JPEG", quality=JPEG_QUALITY, optimize=True)


def extract_tum_tgz(tgz_path: Path, stride: int = 3, max_frames: int = 600) -> dict:
    scene_name = tgz_path.stem.replace("rgbd_dataset_", "")
    assert_not_eval_scene(scene_name)
    scene_out = OUT_DIR / scene_name
    scene_out.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix=f"tum_{scene_name}_") as tmp:
        subprocess.run(
            ["tar", "-xzf", str(tgz_path), "-C", tmp, "--wildcards", "*/rgb/*.png"],
            check=True,
        )
        rgb_files = sorted(Path(tmp).rglob("*.png"))
        selected = rgb_files[::stride][:max_frames]

        def _convert(args: tuple[Path, Path]) -> None:
            src_p, dst_p = args
            with Image.open(src_p) as im:
                center_crop_resize(im).save(dst_p, format="JPEG", quality=JPEG_QUALITY, optimize=True)

        tasks = [(p, scene_out / f"{idx:05d}.jpg") for idx, p in enumerate(selected)]
        with ThreadPoolExecutor(max_workers=8) as ex:
            list(ex.map(_convert, tasks))

    print(f"[TUM] {scene_name}: {len(rgb_files)} total -> {len(tasks)} saved (stride={stride})", flush=True)
    return {
        "name": scene_name,
        "source": "tum_rgbd_disjoint",
        "split": "val" if scene_name in VAL_SCENES else "train",
        "num_frames": len(tasks),
        "dir": scene_name,
    }


def extract_stairs_zip(zip_path: Path, stride: int = 2, max_frames: int = 500) -> list[dict]:
    entries = []
    with zipfile.ZipFile(zip_path, "r") as outer:
        seq_zips = sorted([n for n in outer.namelist() if n.endswith(".zip") and "seq-" in n])
        for seq_name in seq_zips:
            seq_id = Path(seq_name).stem  # seq-01
            scene_name = f"stairs_{seq_id}"
            assert_not_eval_scene(scene_name)
            scene_out = OUT_DIR / scene_name
            scene_out.mkdir(parents=True, exist_ok=True)

            inner_bytes = outer.read(seq_name)
            with zipfile.ZipFile(io.BytesIO(inner_bytes), "r") as inner:
                color_files = sorted(
                    [n for n in inner.namelist() if n.endswith(".color.png")],
                )
                selected = color_files[::stride][:max_frames]
                tasks = [
                    (inner.read(fname), scene_out / f"{idx:05d}.jpg")
                    for idx, fname in enumerate(selected)
                ]

            with ThreadPoolExecutor(max_workers=8) as ex:
                list(ex.map(save_jpg_from_bytes, tasks))

            print(f"[7-Scenes] {scene_name}: {len(color_files)} total -> {len(tasks)} saved (stride={stride})")
            entries.append({
                "name": scene_name,
                "source": "7scenes_stairs_disjoint",
                "split": "val" if scene_name in VAL_SCENES else "train",
                "num_frames": len(tasks),
                "dir": scene_name,
            })
    return entries


def extract_example_scenes() -> list[dict]:
    entries = []
    for name in ("kitchen", "room", "llff_fern", "llff_flower"):
        img_dir = EXAMPLES_DIR / name / "images"
        if not img_dir.exists():
            continue
        scene_name = f"ex_{name}"
        assert_not_eval_scene(scene_name)
        scene_out = OUT_DIR / scene_name
        scene_out.mkdir(parents=True, exist_ok=True)

        files = sorted([p for p in img_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}])
        tasks = [(p.read_bytes(), scene_out / f"{idx:05d}.jpg") for idx, p in enumerate(files)]
        with ThreadPoolExecutor(max_workers=8) as ex:
            list(ex.map(save_jpg_from_bytes, tasks))

        print(f"[Example] {scene_name}: {len(tasks)} saved")
        entries.append({
            "name": scene_name,
            "source": "vggt_examples",
            "split": "val" if scene_name in VAL_SCENES else "train",
            "num_frames": len(tasks),
            "dir": scene_name,
        })
    return entries


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    scenes: list[dict] = []

    for tgz in sorted(RAW_DIR.glob("rgbd_dataset_*.tgz")):
        scenes.append(extract_tum_tgz(tgz, stride=3, max_frames=600))

    stairs_zip = RAW_DIR / "stairs.zip"
    if stairs_zip.exists():
        scenes.extend(extract_stairs_zip(stairs_zip, stride=2, max_frames=500))

    scenes.extend(extract_example_scenes())

    train_frames = sum(s["num_frames"] for s in scenes if s["split"] == "train")
    val_frames = sum(s["num_frames"] for s in scenes if s["split"] == "val")

    manifest = {
        "image_size": [TARGET_W, TARGET_H],
        "jpeg_quality": JPEG_QUALITY,
        "r2_disjoint_verified": True,
        "excluded_eval_scenes": [
            "tum_fr1_desk",
            "tum_fr3_long_office_household",
            "tum_fr3_walking_xyz",
            "tum_fr3_structure_notexture_near",
            "7scenes_heads_seq-01",
        ],
        "num_train_scenes": sum(1 for s in scenes if s["split"] == "train"),
        "num_val_scenes": sum(1 for s in scenes if s["split"] == "val"),
        "num_train_frames": train_frames,
        "num_val_frames": val_frames,
        "scenes": scenes,
    }
    manifest_path = OUT_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nDone! Manifest saved to {manifest_path}")
    print(f"Train: {manifest['num_train_scenes']} scenes, {train_frames} frames")
    print(f"Val:   {manifest['num_val_scenes']} scenes, {val_frames} frames")


if __name__ == "__main__":
    main()
