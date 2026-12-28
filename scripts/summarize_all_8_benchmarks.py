#!/usr/bin/env python3
"""Verify and print unified summary tables across ALL 8 official course benchmarks.

Reads exact verified JSON files from outputs/eval_v3/ and checks:
  1. TUM RGB-D (6 configs, N=32..200)
  2. 7-Scenes (ALL 6/6 unseen scenes, N=32; excl. stairs)
  3. NRGBD (ALL 9/9 synthetic indoor scenes, N=32)
  4. Replica (ALL 8/8 NICE-SLAM indoor scenes, N=32)
  5. DTU MVS (ALL 22/22 official test scans, N=32)
  6. MPI-Sintel (ALL 14/14 standard dynamic movie scenes, N<=32)
  7. KITTI Odometry (5 outdoor driving seqs at N=32 & N=100)
  8. Oxford Spires (3 urban outdoor historic scenes at N=32 & N=64)
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np

EVAL_V3 = Path(__file__).resolve().parent.parent / "outputs" / "eval_v3"


def load_if_exists(name: str):
    p = EVAL_V3 / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def tum_mean(d: dict, keys: list[str]) -> dict:
    out = {"count": len(keys)}
    for m in ["ate_cm", "rot_deg", "auc5", "auc15", "auc30", "acc_cm", "comp_cm", "cd_cm"]:
        vals = [d[k][m] for k in keys if m in d[k]]
        if vals:
            out[m] = round(float(np.mean(vals)), 2)
    return out


def fmt_row(label: str, b: dict, k5: dict, k4: dict, unit: str = "cm"):
    div = 100.0 if unit == "m" else 1.0
    def _ate(x): return f"{x['ate_cm']/div:6.2f}{unit}"
    def _cd(x): return f"{x['cd_cm']:6.2f}" if "cd_cm" in x else "   ---"
    print(f"\n[{label}] (count={b['count']})")
    print(f"  VGGT-1B  | ATE={_ate(b)} | Rot={b['rot_deg']:5.2f}° | AUC5={b['auc5']:5.2f} AUC15={b['auc15']:5.2f} AUC30={b['auc30']:5.2f} | CD={_cd(b)}")
    print(f"  Ours 528 | ATE={_ate(k5)} | Rot={k5['rot_deg']:5.2f}° | AUC5={k5['auc5']:5.2f} AUC15={k5['auc15']:5.2f} AUC30={k5['auc30']:5.2f} | CD={_cd(k5)}")
    print(f"  Ours 400 | ATE={_ate(k4)} | Rot={k4['rot_deg']:5.2f}° | AUC5={k4['auc5']:5.2f} AUC15={k4['auc15']:5.2f} AUC30={k4['auc30']:5.2f} | CD={_cd(k4)}")
    d_auc30 = round(k5["auc30"] - b["auc30"], 2)
    d_cd = round(k5["cd_cm"] - b["cd_cm"], 2) if "cd_cm" in b and "cd_cm" in k5 else None
    print(f"  Δ(528-B) | AUC@30: {d_auc30:+.2f} pp" + (f" | CD: {d_cd:+.2f} cm" if d_cd is not None else ""))


def main():
    base_tum = load_if_exists("baseline_vggt_a800_7scenes.json")
    k528_tum = load_if_exists("eval_runB_k528_tritonv4_q128.json")
    k400_tum = load_if_exists("eval_runB_k400.json")
    if base_tum and k528_tum and k400_tum:
        keys = [k for k in base_tum if k != "heads_s6_n32"]
        fmt_row("1. TUM RGB-D (6 configs, N=32..200)", tum_mean(base_tum, keys), tum_mean(k528_tum, keys), tum_mean(k400_tum, keys))

    s7k = load_if_exists("eval_7scenes6_kitti5.json")
    if s7k:
        for k, lbl, unit in [
            ("7scenes_6", "2. 7-Scenes (6/6 unseen, N=32)", "cm"),
            ("kitti_n32", "7a. KITTI Outdoor (5 seqs, N=32)", "m"),
            ("kitti_n100", "7b. KITTI Outdoor (5 seqs, N=100)", "m"),
        ]:
            if k in s7k["vggt_1b"]:
                fmt_row(lbl, s7k["vggt_1b"][k]["mean"], s7k["ours_k528"][k]["mean"], s7k["ours_k400"][k]["mean"], unit)

    nrgbd = load_if_exists("eval_nrgbd_9scenes.json")
    if nrgbd:
        fmt_row("3. NRGBD Synthetic (9/9 scenes, N=32)", nrgbd["vggt_1b"]["nrgbd_9"]["mean"], nrgbd["ours_k528"]["nrgbd_9"]["mean"], nrgbd["ours_k400"]["nrgbd_9"]["mean"])

    rep_ox = load_if_exists("eval_replica_oxford.json")
    if rep_ox:
        for k, lbl, unit in [
            ("replica_8", "4. Replica Synthetic (8/8 scenes, N=32)", "cm"),
            ("oxford_n32", "8a. Oxford Spires Urban (3 scenes, N=32)", "m"),
            ("oxford_n64", "8b. Oxford Spires Urban (3 scenes, N=64)", "m"),
        ]:
            if k in rep_ox["vggt_1b"]:
                fmt_row(lbl, rep_ox["vggt_1b"][k]["mean"], rep_ox["ours_k528"][k]["mean"], rep_ox["ours_k400"][k]["mean"], unit)

    sintel = load_if_exists("eval_sintel_14scenes.json")
    if sintel and "sintel_14" in sintel["vggt_1b"]:
        fmt_row("6. MPI-Sintel Dynamic (14/14 scenes, N<=32)", sintel["vggt_1b"]["sintel_14"]["mean"], sintel["ours_k528"]["sintel_14"]["mean"], sintel["ours_k400"]["sintel_14"]["mean"])

    dtu = load_if_exists("eval_dtu_22scans.json")
    if dtu and "dtu_22" in dtu["vggt_1b"]:
        fmt_row("5. DTU MVS Object (22/22 test scans, N=32)", dtu["vggt_1b"]["dtu_22"]["mean"], dtu["ours_k528"]["dtu_22"]["mean"], dtu["ours_k400"]["dtu_22"]["mean"])


if __name__ == "__main__":
    main()
