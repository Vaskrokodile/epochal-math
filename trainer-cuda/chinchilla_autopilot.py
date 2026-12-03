#!/usr/bin/env python3
"""
MathFactory-MicroLooped-25M — Continuous Self-Looping Chinchilla Autopilot (to 500.6M tokens!)
==============================================================================================
Runs `chinchilla_round.py` in a clean, isolated child process round after round (freeing 100%
of CUDA memory & CUDA Graph pools between rounds) until `cumulative_tokens >= 500,564,260`
(exact Chinchilla optimal: 20 * 25,028,213 params).

Progressive Depth & Difficulty Schedule:
  - < 260M tokens : K=4 (18 eff L), OLDE_S=2, B=32 (~17.6k tok/s, ~32M tok/round, 30 min/round)
  - 260M - 420M   : K=6 (26 eff L), OLDE_S=3, B=28 (~14.5k tok/s, ~28M tok/round, difficulty=1)
  - 420M - 505M+  : K=8 (34 eff L), OLDE_S=4, B=26 (~12.3k tok/s, ~24M tok/round, difficulty=2 + full eval!)
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

CHINCHILLA_TARGET = 500_564_260
STATE_PATH = Path("E:/epochal-math/data/cuda-runs/mathfactory-25m-epochal/chinchilla_state.json")
ROUND_SCRIPT = Path("E:/epochal-math/trainer-cuda/chinchilla_round.py")


def read_state() -> dict:
    if STATE_PATH.exists():
        return json.loads(STATE_PATH.read_text(encoding="utf-8"))
    return {"round": 7, "cumulative_tokens": 51_315_422}


def pick_round_schedule(cum_tokens: int) -> dict:
    """Adaptive progressive depth, LR, and WDDM-paging-free batch schedule across 500.6M Chinchilla.
    Keeping per-process VRAM ~4.5 GB prevents Windows WDDM PCIe paging (2x faster sustained tok/s!).
    """
    if cum_tokens < 260_000_000:
        # Phase 1: High-speed K=4 pretraining (~4.5 GB VRAM -> ZERO WDDM paging -> ~18k+ tok/s!)
        prog = cum_tokens / 260_000_000
        lr = round(3.8e-4 * (1.0 - 0.35 * prog), 6)
        lr_min = round(lr * 0.45, 6)
        return {
            "k_loops": 4,
            "olde_steps": 2,
            "batch_size": 24,
            "steps": 5200,
            "n_items": 125000,
            "difficulty": 0 if cum_tokens < 150_000_000 else 1,
            "lr": lr,
            "lr_min": lr_min,
            "vram_cap": 0.52,
            "full_eval": False,
        }
    elif cum_tokens < 420_000_000:
        # Phase 2: Progressive Depth Upgrade -> K=6 (26 eff layers, ~4.5 GB VRAM)
        prog = (cum_tokens - 260_000_000) / 160_000_000
        lr = round(2.4e-4 * (1.0 - 0.35 * prog), 6)
        lr_min = round(lr * 0.45, 6)
        return {
            "k_loops": 6,
            "olde_steps": 3,
            "batch_size": 22,
            "steps": 5000,
            "n_items": 125000,
            "difficulty": 1,
            "lr": lr,
            "lr_min": lr_min,
            "vram_cap": 0.52,
            "full_eval": False,
        }
    else:
        # Phase 3: Full Depth Mastery -> K=8 (34 eff layers, ~4.5 GB VRAM) to 500.6M+!
        remaining = max(5_000_000, CHINCHILLA_TARGET - cum_tokens)
        est_tok_per_step = 20 * 248
        steps = min(5000, max(1200, int(remaining / est_tok_per_step) + 150))
        is_final = (cum_tokens + steps * est_tok_per_step) >= CHINCHILLA_TARGET
        return {
            "k_loops": 8,
            "olde_steps": 4,
            "batch_size": 20,
            "steps": steps,
            "n_items": 125000,
            "difficulty": 2,
            "lr": 1.4e-4,
            "lr_min": 3.0e-5,
            "vram_cap": 0.52,
            "full_eval": is_final,
        }


def main() -> None:
    print("============================================================================", flush=True)
    print("  MATHFACTORY-25M V4 — CONTINUOUS CHINCHILLA AUTOPILOT (TARGET: 500.56M)  ", flush=True)
    print("============================================================================", flush=True)

    consecutive_failures = 0
    while True:
        st = read_state()
        cum = int(st.get("cumulative_tokens", 0))
        r_next = int(st.get("round", 0)) + 1
        pct = 100.0 * cum / CHINCHILLA_TARGET

        if cum >= CHINCHILLA_TARGET:
            print(f"\n[CHINCHILLA OPTIMAL ACHIEVED!!] Cumulative: {cum/1e6:.2f}M / 500.56M ({pct:.2f}%)", flush=True)
            print(f"Best Overall (40-set): {st.get('best_overall_40')}% | Best Unseen: {st.get('best_unseen_40')}% | Best Epochal-14: {st.get('best_epochal_14')}%", flush=True)
            break

        sched = pick_round_schedule(cum)
        print(
            f"\n[AUTOPILOT] Launching Round {r_next:02d} | Cum={cum/1e6:.2f}M ({pct:.1f}%) | "
            f"K={sched['k_loops']} OLDE_S={sched['olde_steps']} B={sched['batch_size']} steps={sched['steps']} LR={sched['lr']}",
            flush=True,
        )

        cmd = [
            sys.executable,
            str(ROUND_SCRIPT),
            "--round", str(r_next),
            "--steps", str(sched["steps"]),
            "--batch-size", str(sched["batch_size"]),
            "--k-loops", str(sched["k_loops"]),
            "--olde-steps", str(sched["olde_steps"]),
            "--n-items", str(sched["n_items"]),
            "--difficulty", str(sched["difficulty"]),
            "--lr", str(sched["lr"]),
            "--lr-min", str(sched["lr_min"]),
            "--vram-cap", str(sched["vram_cap"]),
        ]
        if sched["full_eval"]:
            cmd.append("--full-eval")

        t0 = time.perf_counter()
        rc = subprocess.call(cmd)
        dt_min = (time.perf_counter() - t0) / 60.0

        if rc == 0:
            consecutive_failures = 0
            st_after = read_state()
            print(
                f"[AUTOPILOT] Round {r_next:02d} DONE in {dt_min:.1f} min | "
                f"Cum={st_after['cumulative_tokens']/1e6:.2f}M ({100.0*st_after['cumulative_tokens']/CHINCHILLA_TARGET:.2f}%) | "
                f"Best Overall={st_after['best_overall_40']}% (Unseen {st_after['best_unseen_40']}%)",
                flush=True,
            )
            # 10s thermal cooldown between rounds (full GPU memory already freed on subprocess exit!)
            time.sleep(10)
        else:
            consecutive_failures += 1
            print(f"[AUTOPILOT] Round {r_next:02d} exited with code {rc} (failure #{consecutive_failures}); cooling down 20s...", flush=True)
            if consecutive_failures >= 3:
                print("[AUTOPILOT] Stopping after 3 consecutive failures for safety.", flush=True)
                sys.exit(1)
            time.sleep(20)


if __name__ == "__main__":
    main()
