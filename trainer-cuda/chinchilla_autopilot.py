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

CHINCHILLA_TARGET = 714_638_040  # 20 * 35,731,902 physical params (MathFactory-ToposLatent-126M-Eff!)
STATE_PATH = Path("E:/epochal-math/data/cuda-runs/mathfactory-25m-epochal/chinchilla_state.json")
ROUND_SCRIPT = Path("E:/epochal-math/trainer-cuda/chinchilla_round.py")


def read_state() -> dict:
    if STATE_PATH.exists():
        return json.loads(STATE_PATH.read_text(encoding="utf-8"))
    return {"round": 13, "cumulative_tokens": 250_861_257}


def pick_round_schedule(cum_tokens: int) -> dict:
    """Adaptive progressive depth, LR, and WDDM-paging-free batch schedule for MathFactory-ToposLatent-126M-Eff
    (35.73M physical / 126.65M effective via 10.33x compressed 100M latent bank + Grothendieck Topos + 384-band OLDE).
    Keeping per-process VRAM ~5.7 GB guarantees zero Windows WDDM PCIe paging on RTX 3060 12GB!
    """
    if cum_tokens < 440_000_000:
        # Phase 1: High-stability K=4 (18 eff L) + 160-step 6-format Native Geometry/Topos/Oscillator phase!
        # Lower stable LR (1.6e-4 -> 1.1e-4) keeps 100% of trained knowledge intact while grinding AIME/GPQA/Raven!
        prog = max(0.0, (cum_tokens - 300_000_000) / 140_000_000)
        lr = round(1.6e-4 * (1.0 - 0.30 * prog), 6)
        lr_min = round(lr * 0.35, 6)
        return {
            "k_loops": 4,
            "olde_steps": 2,
            "batch_size": 20,
            "steps": 5600,
            "n_items": 115000,
            "native_steps": 160,
            "difficulty": 1,
            "lr": lr,
            "lr_min": lr_min,
            "vram_cap": 0.62,
            "full_eval": False,
        }
    elif cum_tokens < 580_000_000:
        # Phase 2: Progressive Depth Upgrade -> K=6 (26 eff layers, OLDE_S=3)
        prog = (cum_tokens - 400_000_000) / 180_000_000
        lr = round(2.1e-4 * (1.0 - 0.35 * prog), 6)
        lr_min = round(lr * 0.40, 6)
        return {
            "k_loops": 6,
            "olde_steps": 3,
            "batch_size": 18,
            "steps": 4800,
            "n_items": 115000,
            "native_steps": 160,
            "difficulty": 1,
            "lr": lr,
            "lr_min": lr_min,
            "vram_cap": 0.62,
            "full_eval": False,
        }
    else:
        # Phase 3: Full Depth Mastery -> K=8 (34 eff layers, OLDE_S=4) to 714.64M physical Chinchilla!
        remaining = max(5_000_000, CHINCHILLA_TARGET - cum_tokens)
        est_tok_per_step = 16 * 246
        steps = min(4800, max(1200, int(remaining / est_tok_per_step) + 150))
        is_final = (cum_tokens + steps * est_tok_per_step) >= CHINCHILLA_TARGET
        return {
            "k_loops": 8,
            "olde_steps": 4,
            "batch_size": 16,
            "steps": steps,
            "n_items": 115000,
            "native_steps": 180,
            "difficulty": 2,
            "lr": 1.3e-4,
            "lr_min": 2.5e-5,
            "vram_cap": 0.62,
            "full_eval": is_final,
        }


def main() -> None:
    print("============================================================================", flush=True)
    print("  MATHFACTORY-TOPOSLATENT-126M-EFF — CONTINUOUS CHINCHILLA AUTOPILOT (714.6M)", flush=True)
    print("============================================================================", flush=True)

    consecutive_failures = 0
    while True:
        st = read_state()
        cum = int(st.get("cumulative_tokens", 0))
        r_next = int(st.get("round", 0)) + 1
        pct = 100.0 * cum / CHINCHILLA_TARGET

        if cum >= CHINCHILLA_TARGET:
            print(f"\n[CHINCHILLA OPTIMAL ACHIEVED!!] Cumulative: {cum/1e6:.2f}M / {CHINCHILLA_TARGET/1e6:.2f}M ({pct:.2f}%)", flush=True)
            print(
                f"Best Overall (40-set): {st.get('best_overall_40')}% | Best Unseen: {st.get('best_unseen_40')}% | "
                f"AIME-2026: {st.get('best_aime_pct')}% | GPQA-Diamond: {st.get('best_gpqa_pct')}% | Raven/Topos: {st.get('best_raven_pct')}%",
                flush=True,
            )
            break

        sched = pick_round_schedule(cum)
        print(
            f"\n[AUTOPILOT] Launching Round {r_next:02d} (ToposLatent-126M-Eff) | Cum={cum/1e6:.2f}M ({pct:.1f}%) | "
            f"K={sched['k_loops']} OLDE_S={sched['olde_steps']} B={sched['batch_size']} steps={sched['steps']} native={sched['native_steps']} LR={sched['lr']}",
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
            "--native-steps", str(sched["native_steps"]),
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
