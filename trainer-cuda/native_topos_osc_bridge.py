#!/usr/bin/env python3
"""
6-Format Native Geometry, Grothendieck Topos & Multi-Band Oscillator Supervision Bridge (v2.0)
==============================================================================================
Directly trains MathFactory-ToposLatent-126M-Eff on ALL 6 checksummed native binary formats:
  1. `.topos` (MFTP v1) -> Morphism triple sheaf gluing (align glued global sections of view_a,
                           view_b, glued via cosine/InfoNCE + direct 16x8 Heyting Omega BCE +
                           1st Cech cohomology H^1 minimization!).
  2. `.osc`   (MFOS v1) -> 384-band Kuramoto circular phase locking (1 - cos(theta - theta*)) +
                           16x16 Communication-Through-Coherence (CTC) coupling matrix MSE +
                           synchronization order parameter R -> R*!
  3. `.ls`    (MFLS v1) -> 64-D Latent-Space Operator Invariant prediction on S^{63}.
  4. `.mf`    (MFMF v1) -> Differentiable Manifold G-Equivariant symmetry orbit alignment.
  5. `.ebr`   (MFEB v1) -> Contrastive Lyapunov energy wells (E(x, y+) < E(x, y-)).
  6. `.geom`  (MFGM v1) -> Information Geometry Fisher-Rao weights + PTO beta_phi(h) calibration.

All auxiliary projection heads are training-only (0% inference parameter overhead!).
Designed to run cleanly as a 180-step Native Geometry Phase inside EVERY Chinchilla round.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from math_native_formats import read_native_file
from mathfactory_25m import MathFactoryMicroLooped25M


class NativeSixFormatHeads(nn.Module):
    """Training-only projection heads for .ls and .mf/.topos alignment (0% inference cost!)."""

    def __init__(self, d_model: int = 512, ls_dim: int = 64):
        super().__init__()
        self.ls_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, ls_dim),
        )
        self.topos_chart = nn.Linear(d_model, d_model // 2, bias=False)

    def pred_ls(self, h: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.ls_head(h.float()), dim=-1)

    def proj_chart(self, h: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.topos_chart(h.float()), dim=-1)


def _slice_batch(
    seq_arr: np.ndarray,
    plen_arr: np.ndarray,
    len_arr: np.ndarray,
    idxs: np.ndarray,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    lens = len_arr[idxs]
    max_l = max(8, ((int(lens.max()) + 7) // 8) * 8)
    raw = seq_arr[idxs, :max_l]
    plens = plen_arr[idxs]
    B = len(idxs)
    inp = torch.from_numpy(raw[:, :-1].astype(np.int64))
    tgt = torch.full((B, max_l - 1), -100, dtype=torch.long)
    p_end = torch.zeros((B,), dtype=torch.long)
    c_end = torch.zeros((B,), dtype=torch.long)
    for i in range(B):
        L = int(lens[i])
        pl = int(plens[i])
        st = max(0, pl - 1)
        en = min(max_l - 1, L - 1)
        if en > st:
            tgt[i, st:en] = torch.from_numpy(raw[i, st + 1 : en + 1].astype(np.int64))
        p_end[i] = max(0, min(max_l - 2, pl - 1))
        c_end[i] = max(0, min(max_l - 2, en - 1))
    return (
        inp.to(device, non_blocking=True),
        tgt.to(device, non_blocking=True),
        p_end.to(device, non_blocking=True),
        c_end.to(device, non_blocking=True),
    )


def _step_topos(
    model: MathFactoryMicroLooped25M,
    heads: NativeSixFormatHeads,
    data: Dict[str, np.ndarray],
    idxs: np.ndarray,
    device: torch.device,
    use_bf16: bool,
    k_loops: int,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """`.topos` (MFTP v1): Grothendieck Topos sheaf gluing across isomorphic views + Heyting Omega supervision."""
    ia, ta, pa, ca = _slice_batch(data["seq_a"], data["plen_a"], data["len_a"], idxs, device)
    ib, tb, pb, cb = _slice_batch(data["seq_b"], data["plen_b"], data["len_b"], idxs, device)
    ig, tg, pg, cg = _slice_batch(data["seq_g"], data["plen_g"], data["len_g"], idxs, device)
    omega_tgt = torch.from_numpy(data["heyting_omega"][idxs].astype(np.float32)).to(device, non_blocking=True)  # [B, 16, 8]
    B = ia.size(0)
    b_idx = torch.arange(B, device=device)
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float32

    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_bf16):
        la, ax_a = model(ia, k_loops=k_loops, return_aux=True)
        lb, ax_b = model(ib, k_loops=k_loops, return_aux=True)
        lg, ax_g = model(ig, k_loops=k_loops, return_aux=True)
        ce = (
            F.cross_entropy(la.reshape(-1, la.size(-1)), ta.reshape(-1), ignore_index=-100)
            + F.cross_entropy(lb.reshape(-1, lb.size(-1)), tb.reshape(-1), ignore_index=-100)
            + F.cross_entropy(lg.reshape(-1, lg.size(-1)), tg.reshape(-1), ignore_index=-100)
        ) / 3.0

        # 1. Cross-view Global Sheaf Gluing alignment (same abstract law -> same glued Topos global section!)
        sec_a = ax_a.get("topos_section_live")
        sec_b = ax_b.get("topos_section_live")
        sec_g = ax_g.get("topos_section_live")
        if sec_a is not None and sec_b is not None and sec_g is not None:
            za = heads.proj_chart(sec_a[b_idx, pa])
            zb = heads.proj_chart(sec_b[b_idx, pb])
            zg = heads.proj_chart(sec_g[b_idx, pg])
            # InfoNCE across batch so different Raven/Topos rules separate while isomorphic views glue together!
            sim_ab = torch.matmul(za, zb.T) * 8.0
            sim_ag = torch.matmul(za, zg.T) * 8.0
            labels = torch.arange(B, device=device)
            glue_nce = 0.5 * (F.cross_entropy(sim_ab, labels) + F.cross_entropy(sim_ag, labels))
            glue_cos = 0.5 * ((za * zb).sum(dim=-1).mean() + (za * zg).sum(dim=-1).mean())
        else:
            glue_nce = ce.new_zeros(())
            glue_cos = ce.new_zeros(())

        # 2. Direct Subobject Classifier Heyting Omega BCE supervision (FP32 outside autocast!)
        om_g = ax_g.get("topos_heyting_live")
        if om_g is not None:
            with torch.amp.autocast("cuda", enabled=False):
                om_pred = 0.5 * (om_g[b_idx, pg] + om_g[b_idx, cg]).float().clamp(1e-5, 1.0 - 1e-5)
                heyting_loss = F.binary_cross_entropy(om_pred, omega_tgt.float().clamp(0.0, 1.0))
        else:
            heyting_loss = ce.new_zeros(())

        aux = (ax_a["aux_loss"] + ax_b["aux_loss"] + ax_g["aux_loss"]) / 3.0
        total = ce + 0.08 * glue_nce + 0.10 * heyting_loss + aux

    return total, {
        "ce": float(ce.item()),
        "topos_glue_cos": float(glue_cos.item()),
        "topos_heyting": float(heyting_loss.item()),
        "topos_h1": float(ax_g["topos_h1"].item()),
    }


def _step_osc(
    model: MathFactoryMicroLooped25M,
    data: Dict[str, np.ndarray],
    idxs: np.ndarray,
    device: torch.device,
    use_bf16: bool,
    k_loops: int,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """`.osc` (MFOS v1): 384-band Kuramoto circular phase locking + 16x16 CTC coherence matrix + R -> R*."""
    inp, tgt, p_end, c_end = _slice_batch(data["seq_ids"], data["prompt_lens"], data["seq_lens"], idxs, device)
    ph_tgt = torch.from_numpy(data["target_phases"][idxs].astype(np.float32)).to(device, non_blocking=True)  # [B, 384]
    coh_tgt = torch.from_numpy(data["coherence_mat"][idxs].astype(np.float32)).to(device, non_blocking=True)  # [B, 16, 16]
    r_tgt = torch.from_numpy(data["sync_order"][idxs].astype(np.float32)).to(device, non_blocking=True)      # [B]
    B = inp.size(0)
    b_idx = torch.arange(B, device=device)
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float32

    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_bf16):
        logits, aux = model(inp, k_loops=k_loops, return_aux=True)
        ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), ignore_index=-100)

        # 1. Exact 3-octave circular phase locking on T^384 (at answer-end AND prompt-end!)
        theta_live = aux.get("olde_theta_live")
        if theta_live is not None:
            n_m = min(theta_live.size(-1), ph_tgt.size(-1))
            th_ans = theta_live[b_idx, c_end, :n_m].float()
            th_pre = theta_live[b_idx, p_end, :n_m].float()
            phase_loss = (1.0 - torch.cos(th_ans - ph_tgt[:, :n_m])).mean() + 0.5 * (1.0 - torch.cos(th_pre - ph_tgt[:, :n_m])).mean()
        else:
            phase_loss = ce.new_zeros(())

        # 2. 16x16 Communication-Through-Coherence (CTC) coupling matrix supervision!
        c_grp = aux.get("olde_cluster_cos")
        s_grp = aux.get("olde_cluster_sin")
        if c_grp is not None and s_grp is not None:
            ca = c_grp[b_idx, c_end].float()  # [B, 16]
            sa = s_grp[b_idx, c_end].float()  # [B, 16]
            norm = torch.sqrt(ca * ca + sa * sa + 1e-6)
            cu, su = ca / norm, sa / norm
            coh_pred = torch.bmm(cu.unsqueeze(-1), cu.unsqueeze(1)) + torch.bmm(su.unsqueeze(-1), su.unsqueeze(1))
            ctc_loss = F.mse_loss(coh_pred, coh_tgt)
        else:
            ctc_loss = ce.new_zeros(())

        # 3. Kuramoto synchronization order parameter R -> R*
        ord_seq = aux.get("olde_order_per_seq")
        r_loss = F.mse_loss(ord_seq.float(), r_tgt) if ord_seq is not None else ce.new_zeros(())

        total = ce + 0.08 * phase_loss + 0.08 * ctc_loss + 0.04 * r_loss + aux["aux_loss"]

    return total, {
        "ce": float(ce.item()),
        "osc_phase": float(phase_loss.item()),
        "osc_ctc": float(ctc_loss.item()),
        "olde_r": float(aux["olde_order_param"].item()),
    }


def _step_ls(
    model: MathFactoryMicroLooped25M,
    heads: NativeSixFormatHeads,
    data: Dict[str, np.ndarray],
    idxs: np.ndarray,
    device: torch.device,
    use_bf16: bool,
    k_loops: int,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    inp, tgt, p_end, c_end = _slice_batch(data["seq_ids"], data["prompt_lens"], data["seq_lens"], idxs, device)
    inv_t = torch.from_numpy(data["invariants"][idxs].astype(np.float32)).to(device, non_blocking=True)
    B = inp.size(0)
    b_idx = torch.arange(B, device=device)
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float32
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_bf16):
        logits, aux = model(inp, k_loops=k_loops, return_aux=True)
        ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), ignore_index=-100)
        h_live = aux["hidden_live"]
        cos_p = (heads.pred_ls(h_live[b_idx, p_end]) * inv_t).sum(dim=-1)
        cos_a = (heads.pred_ls(h_live[b_idx, c_end]) * inv_t).sum(dim=-1)
        ls_loss = (1.0 - cos_p).mean() + 0.5 * (1.0 - cos_a).mean()
        total = ce + 0.06 * ls_loss + aux["aux_loss"]
    return total, {"ce": float(ce.item()), "ls_cos": float(cos_p.mean().item())}


def _step_mf(
    model: MathFactoryMicroLooped25M,
    heads: NativeSixFormatHeads,
    data: Dict[str, np.ndarray],
    idxs: np.ndarray,
    device: torch.device,
    use_bf16: bool,
    k_loops: int,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    ia, ta, pa, _ = _slice_batch(data["seq_a"], data["plen_a"], data["len_a"], idxs, device)
    ib, tb, pb, _ = _slice_batch(data["seq_b"], data["plen_b"], data["len_b"], idxs, device)
    B = ia.size(0)
    b_idx = torch.arange(B, device=device)
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float32
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_bf16):
        la, ax_a = model(ia, k_loops=k_loops, return_aux=True)
        lb, ax_b = model(ib, k_loops=k_loops, return_aux=True)
        ce = 0.5 * (
            F.cross_entropy(la.reshape(-1, la.size(-1)), ta.reshape(-1), ignore_index=-100)
            + F.cross_entropy(lb.reshape(-1, lb.size(-1)), tb.reshape(-1), ignore_index=-100)
        )
        za = heads.proj_chart(ax_a["hidden_live"][b_idx, pa])
        zb = heads.proj_chart(ax_b["hidden_live"][b_idx, pb])
        nce = F.cross_entropy(torch.matmul(za, zb.T) * 8.0, torch.arange(B, device=device))
        total = ce + 0.06 * nce + 0.5 * (ax_a["aux_loss"] + ax_b["aux_loss"])
    return total, {"ce": float(ce.item()), "mf_cos": float((za * zb).sum(dim=-1).mean().item())}


def _step_ebr_or_geom(
    model: MathFactoryMicroLooped25M,
    ebr_data: Dict[str, np.ndarray],
    geom_data: Dict[str, np.ndarray],
    use_ebr: bool,
    rng: np.random.Generator,
    batch_size: int,
    device: torch.device,
    use_bf16: bool,
    k_loops: int,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float32
    if use_ebr:
        idxs = rng.integers(0, len(ebr_data["pos_ids"]), size=batch_size)
        ip, tp, _, _ = _slice_batch(ebr_data["pos_ids"], ebr_data["plens"], ebr_data["pos_lens"], idxs, device)
        in_, _, _, _ = _slice_batch(ebr_data["neg_ids"], ebr_data["plens"], ebr_data["neg_lens"], idxs, device)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_bf16):
            lp, ax_p = model(ip, k_loops=k_loops, return_aux=True)
            _, ax_n = model(in_, k_loops=k_loops, return_aux=True)
            ce = F.cross_entropy(lp.reshape(-1, lp.size(-1)), tp.reshape(-1), ignore_index=-100)
            ep = ax_p.get("olde_energy_per_seq")
            en = ax_n.get("olde_energy_per_seq")
            ebr_margin = F.relu(0.15 + (ep.float() - en.float())).mean() if (ep is not None and en is not None) else ce.new_zeros(())
            total = ce + 0.08 * ebr_margin + ax_p["aux_loss"]
        return total, {"ce": float(ce.item()), "ebr_margin": float(ebr_margin.item())}
    else:
        idxs = rng.integers(0, len(geom_data["seq_ids"]), size=batch_size)
        inp, tgt, _, _ = _slice_batch(geom_data["seq_ids"], geom_data["prompt_lens"], geom_data["seq_lens"], idxs, device)
        T = inp.size(1)
        b_tgt = torch.from_numpy(geom_data["target_beta"][idxs, :T].astype(np.float32)).to(device, non_blocking=True)
        fw = torch.from_numpy(geom_data["fisher_weight"][idxs, :T].astype(np.float32)).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_bf16):
            logits, aux = model(inp, k_loops=k_loops, return_aux=True)
            per = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), ignore_index=-100, reduction="none").view_as(tgt)
            mask = (tgt != -100).float()
            ce_w = (per * fw * mask).sum() / (fw * mask).sum().clamp_min(1.0)
            beta_live = aux["beta_h_live"].float()
            beta_loss = ((beta_live - b_tgt).pow(2) * mask).sum() / mask.sum().clamp_min(1.0)
            total = ce_w + 0.05 * beta_loss + aux["aux_loss"]
        return total, {"ce": float(ce_w.item()), "beta_mse": float(beta_loss.item())}


def run_six_format_native_phase(
    model: MathFactoryMicroLooped25M,
    native_dir: Path,
    device: torch.device,
    steps: int = 160,
    batch_size: int = 10,
    lr: float = 1.5e-4,
    k_loops: int = 4,
    use_bf16: bool = True,
    seed: int = 42,
    log_fn=print,
) -> Dict[str, float]:
    """Run an interleaved 6-format Native Geometry + Topos + Oscillator training phase
    directly inside a Chinchilla round (heavy emphasis on .topos and .osc!).
    """
    required = {
        "topos": native_dir / "math_topos.topos",
        "osc": native_dir / "math_oscillator.osc",
        "ls": native_dir / "math_latent.ls",
        "mf": native_dir / "math_manifold.mf",
        "ebr": native_dir / "math_resonance.ebr",
        "geom": native_dir / "math_infogeom.geom",
    }
    if not all(p.exists() for p in required.values()):
        log_fn(f"  [6-Format Native Phase] Skipped (missing files in {native_dir})")
        return {"tokens": 0}

    t0 = time.perf_counter()
    datasets = {}
    for k_fmt, path in required.items():
        _, arrs = read_native_file(path, verify_hash=False)
        datasets[k_fmt] = arrs

    heads = NativeSixFormatHeads(d_model=model.cfg.d_model, ls_dim=64).to(device)
    opt = torch.optim.AdamW(
        list(model.parameters()) + list(heads.parameters()),
        lr=lr,
        betas=(0.9, 0.95),
        weight_decay=0.01,
        fused=True,
    )
    rng = np.random.default_rng(seed)
    model.train()

    # Weighted cycle prioritizing .topos (30%) and .osc (30%), plus .ls/.mf/.ebr/.geom (10% each)!
    schedule_cycle = ["topos", "osc", "topos", "osc", "ls", "topos", "osc", "mf", "ebr", "geom"]
    stats_acc: Dict[str, list] = {"topos_glue_cos": [], "topos_h1": [], "osc_phase": [], "osc_ctc": [], "olde_r": [], "ce": []}
    total_toks = 0

    for step in range(1, steps + 1):
        fmt = schedule_cycle[(step - 1) % len(schedule_cycle)]
        prog = (step - 1) / max(1, steps - 1)
        cur_lr = lr * (0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        if fmt == "topos":
            b_sz = max(4, batch_size // 2)
            idxs = rng.integers(0, len(datasets["topos"]["seq_a"]), size=b_sz)
            loss, info = _step_topos(model, heads, datasets["topos"], idxs, device, use_bf16, k_loops)
            total_toks += int(datasets["topos"]["len_a"][idxs].sum() + datasets["topos"]["len_b"][idxs].sum() + datasets["topos"]["len_g"][idxs].sum())
        elif fmt == "osc":
            idxs = rng.integers(0, len(datasets["osc"]["seq_ids"]), size=batch_size)
            loss, info = _step_osc(model, datasets["osc"], idxs, device, use_bf16, k_loops)
            total_toks += int(datasets["osc"]["seq_lens"][idxs].sum())
        elif fmt == "ls":
            idxs = rng.integers(0, len(datasets["ls"]["seq_ids"]), size=batch_size)
            loss, info = _step_ls(model, heads, datasets["ls"], idxs, device, use_bf16, k_loops)
            total_toks += int(datasets["ls"]["seq_lens"][idxs].sum())
        elif fmt == "mf":
            b_sz = max(4, batch_size // 2)
            idxs = rng.integers(0, len(datasets["mf"]["seq_a"]), size=b_sz)
            loss, info = _step_mf(model, heads, datasets["mf"], idxs, device, use_bf16, k_loops)
            total_toks += int(datasets["mf"]["len_a"][idxs].sum() + datasets["mf"]["len_b"][idxs].sum())
        elif fmt == "ebr":
            b_sz = max(4, batch_size // 2)
            loss, info = _step_ebr_or_geom(model, datasets["ebr"], datasets["geom"], True, rng, b_sz, device, use_bf16, k_loops)
            total_toks += b_sz * 160
        else:
            loss, info = _step_ebr_or_geom(model, datasets["ebr"], datasets["geom"], False, rng, batch_size, device, use_bf16, k_loops)
            total_toks += batch_size * 120

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        for k_m, v_m in info.items():
            if k_m in stats_acc:
                stats_acc[k_m].append(v_m)

    del opt, heads, datasets
    torch.cuda.empty_cache()

    def _avg(k_m: str) -> float:
        arr = stats_acc.get(k_m) or []
        return round(float(sum(arr[-12:]) / max(1, len(arr[-12:]))), 4)

    elapsed = round(time.perf_counter() - t0, 1)
    summary = {
        "tokens": total_toks,
        "elapsed_sec": elapsed,
        "ce": _avg("ce"),
        "topos_glue_cos": _avg("topos_glue_cos"),
        "topos_h1": _avg("topos_h1"),
        "osc_phase": _avg("osc_phase"),
        "osc_ctc": _avg("osc_ctc"),
        "olde_r": _avg("olde_r"),
    }
    log_fn(
        f"  [6-Format Native Phase (.topos/.osc/.ls/.mf/.ebr/.geom) | {steps} steps in {elapsed}s] "
        f"CE={summary['ce']:.4f} | ToposGlueCos={summary['topos_glue_cos']:.3f} | ToposH1={summary['topos_h1']:.4f} | "
        f"OscPhase={summary['osc_phase']:.4f} | CTC={summary['osc_ctc']:.4f} | OLDE_R={summary['olde_r']:.3f}"
    )
    return summary
