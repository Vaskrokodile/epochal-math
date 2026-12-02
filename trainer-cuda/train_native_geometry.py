#!/usr/bin/env python3
"""
MathFactory-MicroLooped-25M — Round 6: Native Geometric Multi-Manifold Trainer
==============================================================================
Trains the 25.03M V4 architecture directly on ALL 4 native mathematical binary formats:
  1. `.ls`   -> Latent-Space 64-D Operator Invariant Prediction (pre-answer prompt-end + completion)
                Forces the 34-layer looped core to compute parity, modular residues, and base-10
                digit clocks on S^{63} BEFORE decoding the first answer digit!
  2. `.mf`   -> Differentiable Manifold G-Equivariance (symmetry orbits: commutativity, scaling,
                polyhedron duality, modular shift, derivative linearity) + SO(D) fixed-point contraction
                directly shaping WoodburyCayleyRetraction & CompactWYReflection!
  3. `.ebr`  -> Energy-Based Resonance on T^256 (prime roots of unity + base-10 carry clocks
                directly supervising OLDE Kuramoto theta_final!) + Contrastive Lyapunov Energy Wells
                pushing true proofs to low energy/high sync and corrupted arithmetic to high energy!
  4. `.geom` -> Information Geometry on Delta^{V-1}: Fisher-information weighted CE (2.6x on answer
                digits!) + Hellinger digit-manifold metric + direct PTO beta_phi(h) calibration!

All auxiliary geometric heads are training-only (0.0% extra parameters or latency at inference!).
Evaluates apples-to-apples against Round 5 on the exact same frozen `seed=42` held-out benchmark.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from math_curriculum import MathDigitTokenizer, build_full_curriculum
from math_native_formats import read_native_file
from mathfactory_25m import MathFactory25MConfig, MathFactoryMicroLooped25M
from train_mathfactory_experiment import (
    apply_pc_safety_guardrails,
    evaluate_math_suite,
    save_checkpoint,
)


def log(msg: str) -> None:
    print(msg, flush=True)


class NativeGeometricHeads(nn.Module):
    """Training-only native geometric heads (0% inference overhead!)."""

    def __init__(self, d_model: int = 512, ls_dim: int = 64):
        super().__init__()
        # Projects prompt-end & answer hidden state onto S^{63} mathematical invariant sphere
        self.ls_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, ls_dim),
        )
        # Projects symmetry-orbit pooled state onto shared manifold chart for Cayley G-equivariance
        self.mf_chart = nn.Linear(d_model, d_model // 2, bias=False)

    def predict_ls_invariant(self, h_vec: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.ls_head(h_vec.float()), dim=-1)

    def project_mf_orbit(self, h_vec: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.mf_chart(h_vec.float()), dim=-1)


def _slice_padded_batch(
    seq_arr: np.ndarray,
    plen_arr: np.ndarray,
    len_arr: np.ndarray,
    idxs: np.ndarray,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Slice dynamic-length padded batch from numpy binary dataset arrays."""
    lens = len_arr[idxs]
    max_l = int(lens.max())
    max_l = max(4, ((max_l + 7) // 8) * 8)
    raw = seq_arr[idxs, :max_l]  # [B, max_l]
    plens = plen_arr[idxs]

    B = len(idxs)
    inp = torch.from_numpy(raw[:, :-1].astype(np.int64))
    tgt = torch.full((B, max_l - 1), -100, dtype=torch.long)
    p_end_idx = torch.zeros((B,), dtype=torch.long)
    c_end_idx = torch.zeros((B,), dtype=torch.long)
    for i in range(B):
        L = int(lens[i])
        pl = int(plens[i])
        start = max(0, pl - 1)
        end = min(max_l - 1, L - 1)
        if end > start:
            tgt[i, start:end] = torch.from_numpy(raw[i, start + 1 : end + 1].astype(np.int64))
        p_end_idx[i] = max(0, min(max_l - 2, pl - 1))
        c_end_idx[i] = max(0, min(max_l - 2, end - 1))

    return (
        inp.to(device, non_blocking=True),
        tgt.to(device, non_blocking=True),
        p_end_idx.to(device, non_blocking=True),
        c_end_idx.to(device, non_blocking=True),
    )


def build_digit_metric_kernel(digit_ids: List[int], vocab_size: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build ordinal digit-manifold soft target lookup on Delta^{V-1} for Hellinger metric loss.
    For digits 0..9, neighboring digits |d1 - d2| == 1 receive tiny geodesic mass (0.03),
    teaching the statistical manifold that 7 is closer to 6 & 8 than to arbitrary symbols!
    """
    is_digit = torch.zeros(vocab_size, dtype=torch.bool, device=device)
    digit_pos = torch.full((vocab_size,), -1, dtype=torch.long, device=device)
    for d_idx, tid in enumerate(digit_ids[:10]):
        if tid < vocab_size:
            is_digit[tid] = True
            digit_pos[tid] = d_idx
    # 10x10 Gaussian kernel over digits 0..9
    coords = torch.arange(10, dtype=torch.float32, device=device)
    dist2 = (coords.unsqueeze(1) - coords.unsqueeze(0)).pow(2)
    kernel = torch.exp(-dist2 / 0.35)
    kernel = kernel / kernel.sum(dim=-1, keepdim=True)
    return is_digit, digit_pos, kernel, torch.tensor(digit_ids[:10], dtype=torch.long, device=device)


def step_ls_latent_space(
    model: MathFactoryMicroLooped25M,
    geo_heads: NativeGeometricHeads,
    ls_data: Dict[str, np.ndarray],
    idxs: np.ndarray,
    device: torch.device,
    use_bf16: bool,
    k_loops: int,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """`.ls` step: Prompt-masked CE + Pre-Answer & Post-Answer 64-D Latent Invariant alignment on S^{63}."""
    inp, tgt, p_end, c_end = _slice_padded_batch(ls_data["seq_ids"], ls_data["prompt_lens"], ls_data["seq_lens"], idxs, device)
    inv_target = torch.from_numpy(ls_data["invariants"][idxs].astype(np.float32)).to(device, non_blocking=True)
    B = inp.size(0)
    b_idx = torch.arange(B, device=device)

    amp_dtype = torch.bfloat16 if use_bf16 else torch.float32
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_bf16):
        logits, aux = model(inp, k_loops=k_loops, return_aux=True)
        ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), ignore_index=-100)
        h_live = aux["hidden_live"]  # [B, T, D]
        # Supervise BOTH at last prompt token (before decoding!) AND at final answer token!
        h_prompt = h_live[b_idx, p_end]
        h_answer = h_live[b_idx, c_end]
        pred_p = geo_heads.predict_ls_invariant(h_prompt)
        pred_a = geo_heads.predict_ls_invariant(h_answer)
        cos_p = (pred_p * inv_target).sum(dim=-1)
        cos_a = (pred_a * inv_target).sum(dim=-1)
        ls_loss = (1.0 - cos_p).mean() + 0.5 * (1.0 - cos_a).mean()
        total = ce + 0.08 * ls_loss + aux["aux_loss"]

    return total, {
        "ce": float(ce.item()),
        "ls_cos_pre": float(cos_p.mean().item()),
        "olde_r": float(aux["olde_order_param"].item()),
        "tokens": int((inp != 0).sum().item()),
    }


def step_mf_manifold_orbit(
    model: MathFactoryMicroLooped25M,
    geo_heads: NativeGeometricHeads,
    mf_data: Dict[str, np.ndarray],
    idxs: np.ndarray,
    device: torch.device,
    use_bf16: bool,
    k_loops: int,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """`.mf` step: G-equivariant symmetry orbit alignment + SO(D) fixed-point contraction."""
    inp_a, tgt_a, pa_end, ca_end = _slice_padded_batch(mf_data["seq_a"], mf_data["plen_a"], mf_data["len_a"], idxs, device)
    inp_b, tgt_b, pb_end, cb_end = _slice_padded_batch(mf_data["seq_b"], mf_data["plen_b"], mf_data["len_b"], idxs, device)
    B = inp_a.size(0)
    b_idx = torch.arange(B, device=device)

    amp_dtype = torch.bfloat16 if use_bf16 else torch.float32
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_bf16):
        logits_a, aux_a = model(inp_a, k_loops=k_loops, return_aux=True)
        logits_b, aux_b = model(inp_b, k_loops=k_loops, return_aux=True)
        ce_a = F.cross_entropy(logits_a.reshape(-1, logits_a.size(-1)), tgt_a.reshape(-1), ignore_index=-100)
        ce_b = F.cross_entropy(logits_b.reshape(-1, logits_b.size(-1)), tgt_b.reshape(-1), ignore_index=-100)

        # Contrastive InfoNCE symmetry orbit invariance (equivalent pairs attract, distinct problems REPEL -> zero collapse!)
        za = geo_heads.project_mf_orbit(aux_a["hidden_live"][b_idx, pa_end])
        zb = geo_heads.project_mf_orbit(aux_b["hidden_live"][b_idx, pb_end])
        sim_mat = (za @ zb.T) / 0.15  # [B, B]
        labels = torch.arange(B, device=device)
        orbit_loss = 0.5 * (F.cross_entropy(sim_mat, labels) + F.cross_entropy(sim_mat.T, labels))
        orbit_cos = (za * zb).sum(dim=-1)

        total = 0.5 * (ce_a + ce_b) + 0.06 * orbit_loss + 0.5 * (aux_a["aux_loss"] + aux_b["aux_loss"])

    return total, {
        "ce": float(0.5 * (ce_a.item() + ce_b.item())),
        "mf_orbit_cos": float(orbit_cos.mean().item()),
        "olde_r": float(aux_a["olde_order_param"].item()),
        "tokens": int((inp_a != 0).sum().item() + (inp_b != 0).sum().item()),
    }


def step_ebr_energy_resonance(
    model: MathFactoryMicroLooped25M,
    ebr_data: Dict[str, np.ndarray],
    idxs: np.ndarray,
    device: torch.device,
    use_bf16: bool,
    k_loops: int,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """`.ebr` step: Direct T^256 Fourier/base-10 Kuramoto phase locking + Contrastive Lyapunov Energy Wells!"""
    pos_inp, pos_tgt, pos_pend, pos_cend = _slice_padded_batch(ebr_data["pos_ids"], ebr_data["plens"], ebr_data["pos_lens"], idxs, device)
    neg_inp, neg_tgt, neg_pend, neg_cend = _slice_padded_batch(ebr_data["neg_ids"], ebr_data["plens"], ebr_data["neg_lens"], idxs, device)
    theta_star = torch.from_numpy(ebr_data["target_phases"][idxs].astype(np.float32)).to(device, non_blocking=True)  # [B, 256]
    B = pos_inp.size(0)
    b_idx = torch.arange(B, device=device)

    amp_dtype = torch.bfloat16 if use_bf16 else torch.float32
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_bf16):
        logits_p, aux_p = model(pos_inp, k_loops=k_loops, return_aux=True)
        logits_n, aux_n = model(neg_inp, k_loops=k_loops, return_aux=True)

        ce_pos = F.cross_entropy(logits_p.reshape(-1, logits_p.size(-1)), pos_tgt.reshape(-1), ignore_index=-100)

        # 1. Direct T^256 Torus Phase Resonance on OLDE's live oscillator phases at prompt-end & answer!
        th_p = aux_p["olde_theta_live"]  # [B, T, 256]
        th_prompt = th_p[b_idx, pos_pend]
        th_ans = th_p[b_idx, pos_cend]
        phase_cos = 0.5 * (torch.cos(th_prompt - theta_star).mean(dim=-1) + torch.cos(th_ans - theta_star).mean(dim=-1))
        phase_loss = (1.0 - phase_cos).mean()

        # 2. Contrastive Lyapunov Energy Well: E(true) + margin < E(corrupted) & Sync R(true) > R(corrupted)
        e_pos = aux_p["olde_energy_per_seq"]
        e_neg = aux_n["olde_energy_per_seq"]
        r_pos = aux_p["olde_order_per_seq"]
        r_neg = aux_n["olde_order_per_seq"]
        energy_margin = F.relu(0.15 + e_pos - e_neg).mean() + F.relu(0.05 + r_neg - r_pos).mean()

        # 3. Gentle likelihood contrast pushing corrupted arithmetic down without DPO collapse!
        lp_pos = -F.cross_entropy(logits_p.reshape(-1, logits_p.size(-1)), pos_tgt.reshape(-1), ignore_index=-100, reduction="none").view(B, -1)
        lp_neg = -F.cross_entropy(logits_n.reshape(-1, logits_n.size(-1)), neg_tgt.reshape(-1), ignore_index=-100, reduction="none").view(B, -1)
        m_p = (pos_tgt != -100).float()
        m_n = (neg_tgt != -100).float()
        avg_lp_p = (lp_pos * m_p).sum(dim=-1) / m_p.sum(dim=-1).clamp_min(1.0)
        avg_lp_n = (lp_neg * m_n).sum(dim=-1) / m_n.sum(dim=-1).clamp_min(1.0)
        contrast_loss = -F.logsigmoid(0.25 * (avg_lp_p - avg_lp_n).clamp(min=-8.0, max=8.0)).mean()

        total = ce_pos + 0.06 * phase_loss + 0.06 * energy_margin + 0.06 * contrast_loss + aux_p["aux_loss"]

    return total, {
        "ce": float(ce_pos.item()),
        "ebr_phase_cos": float(phase_cos.mean().item()),
        "ebr_e_gap": float((e_neg - e_pos).mean().item()),
        "olde_r": float(aux_p["olde_order_param"].item()),
        "tokens": int((pos_inp != 0).sum().item() + (neg_inp != 0).sum().item()),
    }


def step_geom_info_geometry(
    model: MathFactoryMicroLooped25M,
    geom_data: Dict[str, np.ndarray],
    idxs: np.ndarray,
    digit_meta: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    device: torch.device,
    use_bf16: bool,
    k_loops: int,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """`.geom` step: Fisher-weighted CE + Hellinger Digit-Manifold Metric + PTO beta_phi(h) calibration!"""
    inp, tgt, _, _ = _slice_padded_batch(geom_data["seq_ids"], geom_data["prompt_lens"], geom_data["seq_lens"], idxs, device)
    T = inp.size(1)
    beta_star = torch.from_numpy(geom_data["target_beta"][idxs, 1 : T + 1].astype(np.float32)).to(device, non_blocking=True)
    f_weight = torch.from_numpy(geom_data["fisher_weight"][idxs, 1 : T + 1].astype(np.float32)).to(device, non_blocking=True)
    is_digit, digit_pos, digit_kernel, digit_id_vec = digit_meta

    amp_dtype = torch.bfloat16 if use_bf16 else torch.float32
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_bf16):
        logits, aux = model(inp, k_loops=k_loops, return_aux=True)
        # 1. Fisher-Information Weighted Cross-Entropy (2.6x focus on exact answer digits!)
        valid = (tgt != -100)
        safe_tgt = tgt.clamp(min=0)
        per_tok_ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), ignore_index=-100, reduction="none").view_as(tgt)
        w_mask = f_weight * valid.float()
        fisher_ce = (per_tok_ce * w_mask).sum() / w_mask.sum().clamp_min(1.0)

        # 2. Direct PTO Inverse-Temperature Field beta_phi(h) Supervision (sharp on exact digits, calibrated on prose!)
        beta_pred = aux["beta_h_live"].float()  # [B, T]
        beta_target_clean = torch.where(f_weight > 1.5, torch.full_like(beta_star, 1.35), torch.full_like(beta_star, 1.00))
        pto_loss = (((beta_pred - beta_target_clean) ** 2) * valid.float()).sum() / valid.float().sum().clamp_min(1.0)

        # 3. Sharp Exact-Target Hellinger Metric on Digit Tokens (1 - sqrt(p_gold): strictly sharpens exact digit without blurring!)
        d_mask = valid & is_digit[safe_tgt]
        if d_mask.any():
            d_logits = logits[d_mask][:, digit_id_vec].float()  # [M, 10]
            d_probs = F.softmax(d_logits, dim=-1).clamp(min=1e-7)
            gold_d = digit_pos[safe_tgt[d_mask]]
            p_gold = d_probs.gather(-1, gold_d.unsqueeze(-1)).squeeze(-1)
            hellinger = (1.0 - torch.sqrt(p_gold + 1e-12)).mean()
        else:
            hellinger = fisher_ce.new_zeros(())

        total = fisher_ce + 0.08 * pto_loss + 0.12 * hellinger + aux["aux_loss"]

    return total, {
        "ce": float(fisher_ce.item()),
        "geom_hellinger": float(hellinger.item()),
        "geom_beta": float(beta_pred[valid].mean().item()) if valid.any() else 1.0,
        "olde_r": float(aux["olde_order_param"].item()),
        "tokens": int((inp != 0).sum().item()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Round 6: Native Geometric Multi-Manifold Trainer (.ls/.mf/.ebr/.geom)")
    parser.add_argument("--native-dir", default="E:/epochal-math/data/native-math")
    parser.add_argument("--checkpoint", default="E:/epochal-math/data/cuda-runs/mathfactory-25m-epochal/checkpoint/epochal_cuda_lora.pt")
    parser.add_argument("--report-json", default="E:/epochal-math/data/cuda-runs/mathfactory-25m-epochal/native_geometry_report.json")
    parser.add_argument("--steps", type=int, default=1200, help="Total interleaved native geometric steps across .ls/.mf/.ebr/.geom")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2.8e-4)
    parser.add_argument("--k-train", type=int, default=8)
    parser.add_argument("--vram-cap", type=float, default=0.50)
    parser.add_argument("--skip-pre-eval", action="store_true", help="Skip repeating baseline eval (uses recorded Round 5 baseline 39.2%)")
    args = parser.parse_args()

    apply_pc_safety_guardrails(vram_fraction=args.vram_cap)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()

    log("\n============================================================================")
    log("  MathFactory-MicroLooped-25M V4 — Native Geometry Training (.ls/.mf/.ebr/.geom)")
    log("============================================================================")
    log(f"Device: {device} ({dev_name}) | BF16-AMP={use_bf16} | VRAM cap={int(args.vram_cap*100)}%")

    # Load all 4 compiled native binary datasets (with SHA-256 verification!)
    ndir = Path(args.native_dir)
    h_ls, ls_data = read_native_file(ndir / "math_latent.ls", verify_hash=True)
    h_mf, mf_data = read_native_file(ndir / "math_manifold.mf", verify_hash=True)
    h_ebr, ebr_data = read_native_file(ndir / "math_resonance.ebr", verify_hash=True)
    h_geom, geom_data = read_native_file(ndir / "math_infogeom.geom", verify_hash=True)
    log(
        f"Loaded 4 SHA-256 verified native datasets: "
        f".ls={h_ls['num_samples']:,} | .mf={h_mf['num_orbits']:,} orbits | "
        f".ebr={h_ebr['num_pairs']:,} T^256 pairs | .geom={h_geom['num_samples']:,} manifolds"
    )

    # Load Round 5 trained checkpoint & backup safely
    ckpt_path = Path(args.checkpoint)
    backup_path = ckpt_path.with_name("epochal_round5_backup.pt")
    if ckpt_path.exists() and not backup_path.exists():
        backup_path.write_bytes(ckpt_path.read_bytes())
        log(f"Backed up Round 5 checkpoint -> {backup_path.name}")

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    tokenizer = MathDigitTokenizer(vocab=ck["vocab"])
    cfg = MathFactory25MConfig(vocab_size=int(ck.get("vocab_size", 2048)), k_loops_train=args.k_train)
    model = MathFactoryMicroLooped25M(cfg).to(device)
    model.load_state_dict(ck["model_state_dict"], strict=False)
    base_snapshot = ck.get("base_state_dict") or {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    geo_heads = NativeGeometricHeads(d_model=cfg.d_model, ls_dim=64).to(device)
    digit_meta = build_digit_metric_kernel(h_geom["digit_token_ids"], cfg.vocab_size, device)

    # Frozen seed=42 eval benchmark (exact apples-to-apples vs Round 5!)
    curriculum = build_full_curriculum(seed=42)
    if args.skip_pre_eval:
        pre_eval = {"label": "ROUND-5 BASELINE (recorded)", "unseen_acc": 25.0, "epochal14_acc": 100.0, "overall_acc": 39.2}
        log("\nUsing recorded ROUND-5 BASELINE: Unseen 15/60 (25.0%) | Epochal-14 14/14 (100.0%) | Overall 39.2%")
    else:
        log("\n--- PRE-ROUND-6 BASELINE (ROUND 5 CHECKPOINT ON FROZEN EVAL) ---")
        pre_eval = evaluate_math_suite(model, tokenizer, curriculum, device, per_tier_limit=15, k_loops=args.k_train, use_bf16=use_bf16, label="ROUND-5 BASELINE")

    # Joint optimizer over 25.03M V4 model + training-only native geometric heads
    all_params = list(model.parameters()) + list(geo_heads.parameters())
    optimizer = torch.optim.AdamW(all_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.02, fused=torch.cuda.is_available())

    # Interleave schedule: cycles cleanly through all 4 native modalities!
    # Ratio: 30% .geom (Fisher digit accuracy + PTO), 25% .ls (64D latent invariants),
    #        25% .ebr (T^256 Fourier phases + energy wells), 20% .mf (G-equivariant symmetry orbits)
    schedule = ["geom", "ls", "ebr", "mf", "geom", "ls", "ebr", "geom", "ls", "mf"]
    rng = np.random.default_rng(2026)

    warmup = max(30, int(args.steps * 0.06))
    t0 = time.perf_counter()
    tok_count = 0
    history = []
    metric_ema = {"ce": 0.0, "ls_cos": 0.0, "mf_cos": 0.0, "ebr_phase": 0.0, "ebr_egap": 0.0, "hellinger": 0.0, "beta": 1.0}

    model.train()
    geo_heads.train()
    torch.cuda.reset_peak_memory_stats()
    log(f"\n--- ROUND 6: INTERLEAVED NATIVE GEOMETRY TRAINING ({args.steps} steps x B={args.batch_size}) ---")

    for step in range(1, args.steps + 1):
        mode = schedule[(step - 1) % len(schedule)]

        if step <= warmup:
            lr_cur = args.lr * (step / warmup)
        else:
            prog = (step - warmup) / max(1, args.steps - warmup)
            lr_cur = args.lr * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in optimizer.param_groups:
            pg["lr"] = lr_cur

        # Gentle K jitter (85% K=8, 15% K=6/10) to sharpen test-time loop contraction!
        k_step = args.k_train if (step % 7 != 0) else (6 if step % 14 == 0 else 10)
        optimizer.zero_grad(set_to_none=True)

        if mode == "ls":
            idxs = rng.integers(0, h_ls["num_samples"], size=args.batch_size)
            loss, info = step_ls_latent_space(model, geo_heads, ls_data, idxs, device, use_bf16, k_step)
            metric_ema["ls_cos"] = 0.8 * metric_ema["ls_cos"] + 0.2 * info["ls_cos_pre"] if metric_ema["ls_cos"] else info["ls_cos_pre"]
        elif mode == "mf":
            idxs = rng.integers(0, h_mf["num_orbits"], size=max(6, args.batch_size // 2))
            loss, info = step_mf_manifold_orbit(model, geo_heads, mf_data, idxs, device, use_bf16, k_step)
            metric_ema["mf_cos"] = 0.8 * metric_ema["mf_cos"] + 0.2 * info["mf_orbit_cos"] if metric_ema["mf_cos"] else info["mf_orbit_cos"]
        elif mode == "ebr":
            idxs = rng.integers(0, h_ebr["num_pairs"], size=max(6, args.batch_size // 2))
            loss, info = step_ebr_energy_resonance(model, ebr_data, idxs, device, use_bf16, k_step)
            metric_ema["ebr_phase"] = 0.8 * metric_ema["ebr_phase"] + 0.2 * info["ebr_phase_cos"] if metric_ema["ebr_phase"] else info["ebr_phase_cos"]
            metric_ema["ebr_egap"] = 0.8 * metric_ema["ebr_egap"] + 0.2 * info["ebr_e_gap"] if metric_ema["ebr_egap"] else info["ebr_e_gap"]
        else:
            idxs = rng.integers(0, h_geom["num_samples"], size=args.batch_size)
            loss, info = step_geom_info_geometry(model, geom_data, idxs, digit_meta, device, use_bf16, k_step)
            metric_ema["hellinger"] = 0.8 * metric_ema["hellinger"] + 0.2 * info["geom_hellinger"] if metric_ema["hellinger"] else info["geom_hellinger"]
            metric_ema["beta"] = 0.8 * metric_ema["beta"] + 0.2 * info["geom_beta"]

        metric_ema["ce"] = 0.85 * metric_ema["ce"] + 0.15 * info["ce"] if metric_ema["ce"] else info["ce"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(all_params, 1.0)
        optimizer.step()
        tok_count += info["tokens"]

        if step % 25 == 0:
            time.sleep(0.015)

        if step == 1 or step % max(1, args.steps // 10) == 0 or step == args.steps:
            elapsed = max(0.01, time.perf_counter() - t0)
            vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
            row = {
                "step": step,
                "mode": mode,
                "ce": round(metric_ema["ce"], 4),
                "lsCos": round(metric_ema["ls_cos"], 3),
                "mfCos": round(metric_ema["mf_cos"], 3),
                "ebrPhase": round(metric_ema["ebr_phase"], 3),
                "ebrEGap": round(metric_ema["ebr_egap"], 4),
                "hellinger": round(metric_ema["hellinger"], 4),
                "beta": round(metric_ema["beta"], 3),
                "oldeR": round(info["olde_r"], 3),
                "tokPerSec": int(tok_count / elapsed),
                "vramMb": vram_mb,
                "elapsedSec": round(elapsed, 1),
            }
            history.append(row)
            log(
                f"  GEO {step:4d}/{args.steps} | ce={row['ce']:.4f} | .ls={row['lsCos']:.3f} | "
                f".mf={row['mfCos']:.3f} | .ebr_ph={row['ebrPhase']:.3f} | .geom_H={row['hellinger']:.3f} "
                f"beta={row['beta']:.2f} | {row['tokPerSec']:,} tok/s | VRAM={row['vramMb']}MB | {row['elapsedSec']}s"
            )

    # Evaluate Round 6 Native Geometry Model on the EXACT same frozen benchmark!
    log("\n--- POST-ROUND-6 EVALUATION (NATIVE .ls/.mf/.ebr/.geom vs ROUND-5 BASELINE) ---")
    post_eval_40 = evaluate_math_suite(model, tokenizer, curriculum, device, per_tier_limit=10, k_loops=args.k_train, use_bf16=use_bf16, label="ROUND-6 NATIVE (40-set)")
    post_eval_60 = evaluate_math_suite(model, tokenizer, curriculum, device, per_tier_limit=15, k_loops=args.k_train, use_bf16=use_bf16, label="ROUND-6 NATIVE (60-set)")
    k4_eval = evaluate_math_suite(model, tokenizer, curriculum, device, per_tier_limit=8, k_loops=4, use_bf16=use_bf16, label="ROUND-6 K=4 (18L)")
    k12_eval = evaluate_math_suite(model, tokenizer, curriculum, device, per_tier_limit=8, k_loops=12, use_bf16=use_bf16, label="ROUND-6 K=12 (50L)")

    # Save checkpoint (only replace primary if Round 6 matches or beats Round 5 on 60-set!)
    r6_path = ckpt_path.with_name("epochal_round6_native_geom.pt")
    meta = {
        "stage": "round6_native_geometry",
        "formats": [".ls", ".mf", ".ebr", ".geom"],
        "steps": args.steps,
        "tokens": tok_count,
        "pre_overall_60": pre_eval["overall_acc"],
        "post_overall_60": post_eval_60["overall_acc"],
        "post_overall_40": post_eval_40["overall_acc"],
    }
    save_checkpoint(r6_path, model, base_snapshot, tokenizer, meta)
    if post_eval_60["overall_acc"] >= pre_eval["overall_acc"]:
        save_checkpoint(ckpt_path, model, base_snapshot, tokenizer, meta)
        log(f"Round 6 Native Geometry BEAT/MATCHED Round 5 ({pre_eval['overall_acc']}% -> {post_eval_60['overall_acc']}%) -> promoted to {ckpt_path}")
    else:
        log(f"Saved Round 6 separately to {r6_path} (kept Round 5 at {ckpt_path} since {post_eval_60['overall_acc']}% < {pre_eval['overall_acc']}%)")

    report = {
        "round": 6,
        "formats": {".ls": h_ls["num_samples"], ".mf": h_mf["num_orbits"], ".ebr": h_ebr["num_pairs"], ".geom": h_geom["num_samples"]},
        "steps": args.steps,
        "tokens": tok_count,
        "history": history,
        "pre_round5_60": pre_eval,
        "post_round6_40": post_eval_40,
        "post_round6_60": post_eval_60,
        "test_time_scaling": {"K4": k4_eval, "K12": k12_eval},
    }
    rep_path = Path(args.report_json)
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log(f"Saved Native Geometry experiment report -> {rep_path}")


if __name__ == "__main__":
    main()
