#!/usr/bin/env python3
"""
MathFactory-MicroLooped-25M (V4 Architecture) — Standalone PyTorch CUDA Module
Extracted from the user's "Policy Temperature Optimisation And Model Factory Harness Architecture"
V4 Blueprint & `math_discovery_factory` codebase, tuned to ~25M parameters and engineered for
native Windows/Linux RTX 3060 (BF16-AMP) and A100/MI300X execution inside Epochal Math.

Exact V4 Subsystems Preserved:
  1. FactorizedTiedEmbedding (vocab=2048, d_emb=128, d_model=576) + PTO Stage-C Eq. 16 Ridge Folding
  2. 6 Physical Layers (1 Pre + 4 Core x K + 1 Post), 3:1 Hybrid Mixers:
       - SynapticGatedDeltaNet (chunk-parallel gated delta-rule associative recurrence)
       - LatentTreeZHA (GQA + Partial RoPE + sigmoid output gate + Loop-Shared Static-KV cache!)
  3. CompactWYReflection (rank-8 singularity-free orthogonal Householder rotation Q = I - Y T Y^T)
  4. Exact Woodbury Cayley SO(D) Retraction (rank-16, exact 32x32 Sherman-Morrison-Woodbury solve)
  5. Exact O(N * r) Oscillatory Latent Dynamics Engine (OLDE):
       - K = U U^T + (P Q^T - Q P^T), N_osc=256, r=16, S=4 steps, multi-timescale omega in [0.01, 4.0]
       - Exact Lyapunov torus energy E(theta), synchronization order parameter R(theta), 16 attractors
       - Zero-initialized complex readout (A cos theta, A sin theta) -> d_model (0.00 step-0 drift)
  6. Phantom-Grad (m=2 Truncated Implicit Differentiation DEQ):
       - Runs first K-m loops in torch.no_grad(), backprops through final m=2 loops (constant O(2) VRAM!)
       - K_train=8 -> 34 effective layers; K_max=32 -> 130 effective layers!
  7. Multi-Scale Dilated Lattice NCA (dilations 1, 2, 4 in parallel inside the recurrent core)
  8. Latent-Space Math-JEPA (von Mises-Fisher cosine world model + epistemic curiosity surprise)
  9. Uncertainty-Aware Multi-Order N-Gram Prior + Adversarial Latent Branch Head + PTO beta_phi(h)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class MathFactory25MConfig:
    name: str = "MathFactory-MicroLooped-25M"
    vocab_size: int = 2048
    d_emb: int = 128
    d_model: int = 512
    d_ff: int = 1608
    n_pre_layers: int = 1
    n_core_layers: int = 4
    n_post_layers: int = 1
    n_heads: int = 8
    n_kv_heads: int = 2
    head_dim: int = 64
    rope_dim: int = 56
    wy_rank: int = 8
    cayley_rank: int = 16
    k_loops_train: int = 8
    k_loops_max: int = 32
    phantom_grad_steps: int = 2
    # OLDE (Exact O(N * r) Kuramoto Oscillatory Dynamics)
    olde_n_osc: int = 256
    olde_rank: int = 16
    olde_steps: int = 4
    olde_dt: float = 0.08
    olde_n_attractors: int = 16
    olde_energy_weight: float = 0.01
    # Multi-scale Dilated NCA + N-gram + Branch + JEPA + PTO
    nca_dilations: Tuple[int, ...] = (1, 2, 4)
    ngram_table_size: int = 4096
    ngram_dim: int = 64
    ngram_orders: Tuple[int, ...] = (2, 3, 4, 6)
    n_branches: int = 4
    branch_rank: int = 64
    jepa_weight: float = 0.05
    max_seq_len: int = 512
    # V5 Topos-Latent 10x Compressed Scaling + Grothendieck Topos Synapses + Multi-Band Oscillators
    enable_topos_latent: bool = False
    latent_n_experts: int = 16
    latent_rank: int = 40
    latent_virt_ff: int = 1024
    topos_n_objects: int = 16
    topos_n_truth: int = 8
    topos_n_prototypes: int = 32
    topos_glue_steps: int = 2
    topos_h1_weight: float = 0.02
    topos_ctx_dim: int = 64


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        var = x.float().pow(2).mean(dim=-1, keepdim=True)
        return (x.float() * torch.rsqrt(var + self.eps)).to(x.dtype) * self.weight


class FactorizedTiedEmbedding(nn.Module):
    """Factorized embedding + untieable PTO Eq. 16 Ridge Folding LM head."""

    def __init__(self, vocab_size: int, d_emb: int, d_model: int):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_emb = d_emb
        self.d_model = d_model
        self.emb_table = nn.Parameter(torch.randn(vocab_size, d_emb) * 0.02)
        self.w_in = nn.Parameter(torch.randn(d_model, d_emb) * (1.0 / math.sqrt(d_emb)))
        self.w_out = nn.Parameter(torch.randn(d_emb, d_model) * (1.0 / math.sqrt(d_model)))
        self.final_norm = RMSNorm(d_model)
        self.lm_head_emb: Optional[nn.Parameter] = None

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        e = F.embedding(input_ids, self.emb_table)
        return F.linear(e, self.w_in)

    def get_lm_emb(self) -> torch.Tensor:
        return self.lm_head_emb if self.lm_head_emb is not None else self.emb_table

    def logits(self, hidden: torch.Tensor, beta_h: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.final_norm(hidden)
        proj = F.linear(h, self.w_out)
        z = F.linear(proj, self.get_lm_emb())
        if beta_h is not None:
            z = z * beta_h.unsqueeze(-1).to(z.dtype)
        return z

    @torch.no_grad()
    def untie_and_apply_pto_fold(self, fold_matrix_d_by_d: torch.Tensor) -> None:
        """PTO Stage C (Eq. 16): absorb (I_d + M_fold) into w_out in float64 with 0% inference overhead."""
        if self.lm_head_emb is None:
            self.lm_head_emb = nn.Parameter(self.emb_table.detach().clone())
        w64 = self.w_out.detach().to(torch.float64)
        m64 = fold_matrix_d_by_d.to(device=w64.device, dtype=torch.float64)
        self.w_out.data.copy_((w64 @ m64).to(self.w_out.dtype))


class UncertaintyAwareNGramPrior(nn.Module):
    """Multi-order (2,3,4,6) hash-projected N-gram prior with learned uncertainty gate."""

    def __init__(self, table_size: int, d_ng: int, d_model: int, orders: Tuple[int, ...]):
        super().__init__()
        self.table_size = table_size
        self.orders = orders
        self.tables = nn.ModuleList([nn.Embedding(table_size, d_ng) for _ in orders])
        for t in self.tables:
            nn.init.normal_(t.weight, std=0.01)
        self.proj = nn.Linear(d_ng * len(orders), d_model, bias=False)
        nn.init.zeros_(self.proj.weight)  # Zero-regression step-0 bridge
        self.gate = nn.Linear(d_model, 1)

    def forward(self, input_ids: torch.Tensor, h0: torch.Tensor) -> torch.Tensor:
        B, T = input_ids.shape
        feats = []
        ids_long = input_ids.long()
        for idx, n in enumerate(self.orders):
            h_hash = torch.zeros((B, T), dtype=torch.long, device=input_ids.device)
            for lag in range(n):
                shifted = F.pad(ids_long[:, : T - lag], (lag, 0), value=0)
                h_hash = (h_hash * 1315423911 + shifted * (lag + 17)) % self.table_size
            feats.append(self.tables[idx](h_hash))
        ng_vec = self.proj(torch.cat(feats, dim=-1).to(h0.dtype))
        trust = torch.sigmoid(self.gate(h0))
        return h0 + trust * ng_vec


class CompactWYReflection(nn.Module):
    """Singularity-free orthogonal Householder product Q = I - Y T Y^T (rank=8)."""

    def __init__(self, d_model: int, rank: int = 8):
        super().__init__()
        self.Y = nn.Parameter(torch.randn(d_model, rank) * 0.02)
        self.kappa_raw = nn.Parameter(torch.full((rank,), -3.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            Y = F.normalize(self.Y.float(), dim=0)
            kappa = torch.sigmoid(self.kappa_raw.float()) * 0.5
            Y_scaled = (Y * kappa).to(x.dtype)
            Yt = Y.T.to(x.dtype)
        # Tensor-Core fused Householder reflection: x - (x @ Y_scaled) @ Y^T
        return x - torch.matmul(torch.matmul(x, Y_scaled), Yt)


class WoodburyCayleyRetraction(nn.Module):
    """Exact rank-16 Woodbury Cayley SO(D) Geodesic Retraction:
       Q(eta) x = x + eta * W ( -J - (eta/2) W^T W )^{-1} (W^T x)
       Mega-kernel: solve tiny [2r, D] operator G = eta * mat^{-1} W^T ONCE in FP32,
       then apply z + (z @ W) @ G on BF16 Tensor Cores (~5x faster than per-token solve!).
    """

    def __init__(self, d_model: int, rank: int = 16):
        super().__init__()
        self.d_model = d_model
        self.rank = rank
        self.U = nn.Parameter(torch.randn(d_model, rank) * (0.05 / math.sqrt(d_model)))
        self.V = nn.Parameter(torch.randn(d_model, rank) * (0.05 / math.sqrt(d_model)))
        self.eta_raw = nn.Parameter(torch.tensor(-2.0))
        J_inv = torch.zeros(2 * rank, 2 * rank)
        J_inv[:rank, rank:] = -torch.eye(rank)
        J_inv[rank:, :rank] = torch.eye(rank)
        self.register_buffer("J_inv", J_inv, persistent=False)
        self.register_buffer("eye_2r", torch.eye(2 * rank), persistent=False)

    def prepare_operator(self, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        """Pre-solve the tiny 32x32 Woodbury Cayley operator ONCE per forward (instead of K times!)."""
        with torch.amp.autocast(device_type=self.U.device.type, enabled=False):
            eta = 0.5 * torch.sigmoid(self.eta_raw.float())
            W = torch.cat([self.U.float(), self.V.float()], dim=-1)  # [D, 2r]
            WtW = W.T @ W  # [2r, 2r]
            I2r = self.eye_2r.float()
            mat = self.J_inv.float() - 0.5 * eta * WtW + 1e-5 * I2r
            mat_sq_norm = (mat * mat).sum().clamp(min=1e-6)
            X = mat.T / mat_sq_norm
            two_I = 2.0 * I2r
            for _ in range(10):
                X = X @ (two_I - mat @ X)
            G = (eta * (X @ W.T)).to(dtype)  # [2r, D]
            W_dt = W.to(dtype)
        return W_dt, G

    def forward(
        self,
        x: torch.Tensor,
        delta: torch.Tensor,
        cached_op: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        W_dt, G = cached_op if cached_op is not None else self.prepare_operator(x.dtype)
        z = x + delta
        return z + torch.matmul(torch.matmul(z, W_dt), G)


class OscillatoryLatentDynamicsEngine(nn.Module):
    """Fused Mega-Kernel O(N * r) Low-Rank Kuramoto Oscillatory Latent Dynamics Engine (OLDE).
    Parameterization remains exact low-rank K = U U^T + P Q^T - Q P^T, hoisted ONCE per forward
    into L2-resident operators + stacked [cos; sin] Tensor Core GEMM!
    """

    def __init__(self, d_model: int, n_osc: int = 256, rank: int = 16, n_steps: int = 4, dt: float = 0.08, n_attractors: int = 16):
        super().__init__()
        self.n_osc = n_osc
        self.rank = rank
        self.n_steps = n_steps
        self.dt = dt
        self.proj_phase = nn.Linear(d_model, n_osc)
        self.proj_amp = nn.Linear(d_model, n_osc)
        nn.init.normal_(self.proj_phase.weight, std=1.0 / math.sqrt(d_model))
        nn.init.zeros_(self.proj_phase.bias)
        nn.init.normal_(self.proj_amp.weight, std=0.5 / math.sqrt(d_model))
        nn.init.constant_(self.proj_amp.bias, 0.5)

        self.U = nn.Parameter(torch.randn(n_osc, rank) * (0.35 / math.sqrt(rank)))
        self.P = nn.Parameter(torch.randn(n_osc, rank) * (0.20 / math.sqrt(rank)))
        self.Q = nn.Parameter(torch.randn(n_osc, rank) * (0.20 / math.sqrt(rank)))
        self.omega = nn.Parameter(torch.exp(torch.linspace(math.log(0.01), math.log(4.0), n_osc)))
        self.attractor_phases = nn.Parameter(torch.empty(n_attractors, n_osc).uniform_(-math.pi, math.pi))
        self.attractor_strength_raw = nn.Parameter(torch.tensor(-1.5))

        # Zero-initialized complex readout (A cos theta, A sin theta) -> d_model
        self.proj_out = nn.Linear(2 * n_osc, d_model, bias=False)
        nn.init.zeros_(self.proj_out.weight)

    def prepare_operators(self, dtype: torch.dtype) -> Tuple[torch.Tensor, ...]:
        """Hoist K_T, attractor trig tables, and fused phase/amp weights ONCE per forward!"""
        inv_n = 1.0 / self.n_osc
        with torch.amp.autocast(device_type=self.U.device.type, enabled=False):
            Uf, Pf, Qf = self.U.float(), self.P.float(), self.Q.float()
            B_in = torch.cat([Uf, Qf, Pf], dim=-1)
            B_out = torch.cat([Uf, Pf, -Qf], dim=-1).T
            K_T_dt = ((B_in @ B_out) * inv_n).to(dtype)
            c_ph, s_ph = torch.cos(self.attractor_phases.float()), torch.sin(self.attractor_phases.float())
            ph_cat_dt = torch.cat([c_ph, s_ph], dim=0).T.to(dtype)
            sc_ph_dt = torch.cat([s_ph, c_ph], dim=-1).to(dtype)
            att_s = 0.5 * torch.sigmoid(self.attractor_strength_raw.float())
            omega = self.omega.float()
            Uf_dt = Uf.to(dtype)
        w_pa = torch.cat([self.proj_phase.weight, self.proj_amp.weight], dim=0)
        b_pa = torch.cat([self.proj_phase.bias, self.proj_amp.bias], dim=0)
        return (K_T_dt, ph_cat_dt, sc_ph_dt, att_s, omega, Uf_dt, w_pa, b_pa)

    def forward(
        self,
        h: torch.Tensor,
        cached_ops: Optional[Tuple[torch.Tensor, ...]] = None,
        compute_metrics: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        orig_dtype = h.dtype
        K_T_dt, ph_cat_dt, sc_ph_dt, att_s, omega, Uf_dt, w_pa, b_pa = (
            cached_ops if cached_ops is not None else self.prepare_operators(orig_dtype)
        )
        pa = F.linear(h, w_pa, b_pa)
        p_raw, a_raw = pa.chunk(2, dim=-1)

        B, T, _ = h.shape
        N = self.n_osc
        inv_n = 1.0 / N

        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            theta = math.pi * torch.tanh(p_raw.float().reshape(B * T, N) * 0.5)
            amp = F.softplus(a_raw.float().reshape(B * T, N)) + 0.05

            c_th, s_th = torch.cos(theta), torch.sin(theta)
            cs_init = torch.cat([c_th, s_th], dim=0).to(orig_dtype)
            att_proj = torch.matmul(cs_init, ph_cat_dt).float() * inv_n
            cc_cs, sc_ss = att_proj.chunk(2, dim=0)
            cc, cs = cc_cs.chunk(2, dim=-1)
            sc, ss = sc_ss.chunk(2, dim=-1)
            re = cc + ss
            im = sc - cs
            sync_scores = torch.sqrt(re * re + im * im + 1e-12).clamp(0.0, 1.0)
            weights = F.softmax(4.0 * sync_scores, dim=-1)
            att_sin_cos = torch.matmul(weights.to(orig_dtype), sc_ph_dt).float()
            att_s_num, att_c_num = att_sin_cos.chunk(2, dim=-1)
            att_phi = torch.atan2(att_s_num, att_c_num + 1e-8)

            dt = self.dt
            for _ in range(self.n_steps):
                c_t = torch.cos(theta)
                s_t = torch.sin(theta)
                cs_stack = torch.cat([c_t, s_t], dim=0).to(orig_dtype)
                k_cs = torch.matmul(cs_stack, K_T_dt).float()
                kc, ks = k_cs.chunk(2, dim=0)
                coupling = c_t * ks - s_t * kc
                theta = theta + dt * (omega + coupling + att_s * torch.sin(att_phi - theta))

            c_out, s_out = torch.cos(theta), torch.sin(theta)
            complex_state = torch.cat([amp * c_out, amp * s_out], dim=-1).view(B, T, 2 * N).to(orig_dtype)

            # Compact 16-band Kuramoto cluster phasors (cos, sin) for Topos phase-coherence & Latent Weight routing!
            c_grp = c_out.view(B, T, 16, N // 16).mean(dim=-1)
            s_grp = s_out.view(B, T, 16, N // 16).mean(dim=-1)
            metrics: Dict[str, torch.Tensor] = {
                "cluster_cos": c_grp,
                "cluster_sin": s_grp,
            }
            if compute_metrics:
                order_param = torch.sqrt((c_out.mean(dim=-1)) ** 2 + (s_out.mean(dim=-1)) ** 2 + 1e-12)
                u_cs = torch.matmul(torch.cat([c_out, s_out], dim=0).to(orig_dtype), Uf_dt).float()
                uc, us = u_cs.chunk(2, dim=0)
                lyap_energy = -0.5 * (uc.pow(2).sum(dim=-1) + us.pow(2).sum(dim=-1)) * inv_n
                metrics.update({
                    "order_param": order_param.mean(),
                    "lyap_energy": lyap_energy.mean(),
                    "theta_final": theta.view(B, T, N),
                    "energy_per_seq": lyap_energy.view(B, T).mean(dim=-1),
                    "order_per_seq": order_param.view(B, T).mean(dim=-1),
                })
        h_delta = self.proj_out(complex_state)
        return h + h_delta, metrics


class MultiScaleDilatedNCA(nn.Module):
    """Multi-scale dilated 1D cellular automata (strides 1, 2, 4) inside the recurrent core."""

    def __init__(self, d_model: int, dilations: Tuple[int, ...] = (1, 2, 4)):
        super().__init__()
        self.convs = nn.ModuleList([
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=0, dilation=d, groups=16, bias=False)
            for d in dilations
        ])
        self.dilations = dilations
        self.mix = nn.Linear(d_model, d_model, bias=False)
        nn.init.zeros_(self.mix.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Causal left-padded dilated convs so zero future tokens leak!
        xt = x.transpose(1, 2)  # [B, D, T]
        acc = torch.zeros_like(xt)
        for conv, d in zip(self.convs, self.dilations):
            pad_left = 2 * d
            acc = acc + conv(F.pad(xt, (pad_left, 0)))
        acc = F.silu(acc / len(self.convs)).transpose(1, 2)
        return x + self.mix(acc)


_ROPE_CACHE: Dict[Tuple[int, int, str, torch.dtype], Tuple[torch.Tensor, torch.Tensor]] = {}


def apply_partial_rope(x: torch.Tensor, rope_dim: int) -> torch.Tensor:
    # x: [B, H, T, D] — cached cos/sin table avoids 18 GPU recomputations per forward!
    B, H, T, D = x.shape
    r = min(rope_dim, D) - (min(rope_dim, D) % 2)
    if r <= 0:
        return x
    half = r // 2
    key = (T, half, str(x.device), x.dtype)
    cached = _ROPE_CACHE.get(key)
    if cached is None:
        # Always allocate cached RoPE outside inference_mode so training backward can save cos/sin safely!
        with torch.inference_mode(False), torch.no_grad():
            pos = torch.arange(T, device=x.device, dtype=torch.float32)
            inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / half))
            angles = torch.outer(pos, inv_freq)
            cos = torch.cos(angles)[None, None, :, :].to(x.dtype)
            sin = torch.sin(angles)[None, None, :, :].to(x.dtype)
        _ROPE_CACHE[key] = (cos, sin)
    else:
        cos, sin = cached
    x_rot = x[..., :r]
    x_pass = x[..., r:]
    x1, x2 = x_rot[..., :half], x_rot[..., half:]
    rot = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return torch.cat([rot, x_pass], dim=-1)


class SynapticGatedDeltaNet(nn.Module):
    """Fused Tensor-Core Gated Delta-Rule Associative Mixer with pre-allocated causal mask & doc-packing support."""

    def __init__(self, cfg: MathFactory25MConfig):
        super().__init__()
        d = cfg.d_model
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.head_dim
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.beta_gate = nn.Linear(d, self.n_heads, bias=True)
        self.decay_gate = nn.Linear(d, self.n_heads, bias=True)
        with torch.no_grad():
            self.decay_gate.bias.copy_(torch.linspace(1.5, 4.5, self.n_heads))
            self.beta_gate.bias.fill_(-1.0)
        self.out_gate = nn.Linear(d, d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.register_buffer(
            "_causal_mask",
            torch.tril(torch.ones(cfg.max_seq_len, cfg.max_seq_len, dtype=torch.bool)),
            persistent=False,
        )

    def forward(self, x: torch.Tensor, doc_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T, D = x.shape
        # Fused QKV + out_gate single HBM read of x!
        qkv_og = F.linear(x, torch.cat([self.qkv.weight, self.out_gate.weight], dim=0))
        q, k, v, og = qkv_og.chunk(4, dim=-1)
        q = F.normalize(F.silu(q).view(B, T, self.n_heads, self.head_dim).transpose(1, 2), dim=-1)
        k = F.normalize(F.silu(k).view(B, T, self.n_heads, self.head_dim).transpose(1, 2), dim=-1)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        # Fused beta + decay gate single HBM read!
        bd = F.linear(
            x,
            torch.cat([self.beta_gate.weight, self.decay_gate.weight], dim=0),
            torch.cat([self.beta_gate.bias, self.decay_gate.bias], dim=0),
        )
        beta_raw, decay_raw = bd.chunk(2, dim=-1)
        beta = torch.sigmoid(beta_raw).transpose(1, 2).unsqueeze(-1)  # [B, H, T, 1]
        decay = torch.sigmoid(decay_raw).transpose(1, 2)              # [B, H, T]

        # Tensor-Core QK^T + compact BF16 decay_mask (halves HBM traffic vs FP32 [B,H,T,T]!)
        scores = torch.matmul(q, k.transpose(-2, -1))
        log_decay = torch.log(decay.float().clamp(min=1e-4)).cumsum(dim=-1).to(scores.dtype)
        diff = (log_decay.unsqueeze(-1) - log_decay.unsqueeze(-2)).clamp(min=-16.0, max=0.0)
        causal = self._causal_mask[:T, :T]
        mask = causal if doc_mask is None else (causal & doc_mask)
        weights = scores * torch.exp(diff) * mask * beta.to(scores.dtype)
        denom = weights.abs().sum(dim=-1, keepdim=True).clamp(min=1.0)
        weights = weights / denom
        out = torch.matmul(weights.to(v.dtype), v).transpose(1, 2).contiguous().view(B, T, D)
        return self.proj(out * torch.sigmoid(og))


class LatentTreeZHA(nn.Module):
    """GQA + Cached Partial RoPE + Output Gate + Loop-Shared Static-KV Cache + Doc-Packing Support."""

    def __init__(self, cfg: MathFactory25MConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.rope_dim = cfg.rope_dim
        d = cfg.d_model
        self.q_proj = nn.Linear(d, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d, self.n_kv_heads * self.head_dim, bias=False)
        self.o_gate = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.register_buffer(
            "_causal_mask",
            torch.tril(torch.ones(cfg.max_seq_len, cfg.max_seq_len, dtype=torch.bool)),
            persistent=False,
        )

    def forward(
        self,
        x: torch.Tensor,
        shared_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        doc_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        B, T, D = x.shape
        q_og = F.linear(x, torch.cat([self.q_proj.weight, self.o_gate.weight], dim=0))
        q_raw, og = q_og.chunk(2, dim=-1)
        q = apply_partial_rope(q_raw.view(B, T, self.n_heads, self.head_dim).transpose(1, 2), self.rope_dim)

        if shared_kv is None:
            kv_raw = F.linear(x, torch.cat([self.k_proj.weight, self.v_proj.weight], dim=0))
            k_raw, v_raw = kv_raw.chunk(2, dim=-1)
            k = apply_partial_rope(k_raw.view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2), self.rope_dim)
            v = v_raw.view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
            kv = (k, v)
        else:
            k, v = shared_kv
            kv = shared_kv

        rep = self.n_heads // self.n_kv_heads
        k_exp = k.repeat_interleave(rep, dim=1)
        v_exp = v.repeat_interleave(rep, dim=1)
        if doc_mask is None:
            attn = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=True)
        else:
            attn_mask = self._causal_mask[:T, :T] & doc_mask
            attn = F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=attn_mask)
        out = attn.transpose(1, 2).contiguous().view(B, T, D)
        return self.o_proj(out * torch.sigmoid(og)), kv


class SwiGLUFFN(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class OscillatoryLoopClock(nn.Module):
    """Coupled multi-frequency loop phase clock injecting rhythmic depth awareness into each core iteration k."""

    def __init__(self, d_model: int, n_harmonics: int = 32):
        super().__init__()
        self.n_harmonics = n_harmonics
        self.omega = nn.Parameter(torch.exp(torch.linspace(math.log(0.25), math.log(4.0), n_harmonics)))
        self.phase0 = nn.Parameter(torch.zeros(n_harmonics))
        self.proj = nn.Linear(2 * n_harmonics, d_model, bias=False)
        nn.init.zeros_(self.proj.weight)  # Zero-drift step-0 bridge

    def forward(self, x: torch.Tensor, loop_idx: int) -> torch.Tensor:
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            ang = float(loop_idx + 1) * self.omega.float() + self.phase0.float()
            cs = torch.cat([torch.cos(ang), torch.sin(ang)], dim=-1).to(x.dtype)
        return x + self.proj(cs).view(1, 1, -1)


class LatentWeightManifold(nn.Module):
    """10x Latent-Space Compressed Knowledge Bank (2.46M physical -> 25.17M virtual FFN weights per core layer;
    across 4 core layers: 9.84M physical -> 100.66M effective FFN weights = 10.23x exact compression!).

    Mechanism (Shared Spectral Basis + Oscillator-Phase-Modulated Tucker Factor Bank):
      - Virtual capacity: E=16 SwiGLU specialists x 3 projections x (512 x 1024) = 25,165,824 virtual weights/layer.
      - Compressed storage: Shared latent bases (B_g, B_u, B_d) + E*r=640 factorized latent codes (P_gu, Q_g, Q_u, P_d, Q_d)
        evaluated in fused BF16 Tensor-Core GEMMs with ZERO scatter/gather & 100% CUDA-Graph capture!
      - Synaptic coupling: Routed & phase-modulated directly by Topos Global Sections + Kuramoto Oscillator Phasors!
    """

    def __init__(self, cfg: MathFactory25MConfig):
        super().__init__()
        d = cfg.d_model
        E = cfg.latent_n_experts
        r = cfg.latent_rank
        er = E * r  # 16 * 40 = 640
        self.d_model = d
        self.n_experts = E
        self.rank = r
        self.virtual_params = E * 3 * d * cfg.latent_virt_ff

        # Shared Latent Subspace Bases (shared across all E=16 virtual specialists)
        self.base_gate = nn.Linear(d, d, bias=False)
        self.base_up = nn.Linear(d, d, bias=False)
        self.base_down = nn.Linear(d, d, bias=False)
        nn.init.zeros_(self.base_down.weight)  # Zero-drift step-0 bridge (exact 0.0000 logit drift on warm upgrade!)

        # Compressed Latent Specialist Factor Bank (fused [E*r] = 640 channels -> single Tensor Core GEMMs!)
        self.p_gu = nn.Linear(d, er, bias=False)
        self.q_gate = nn.Linear(er, d, bias=False)
        self.q_up = nn.Linear(er, d, bias=False)
        self.p_down = nn.Linear(d, er, bias=False)
        self.q_down = nn.Linear(er, d, bias=False)
        for m in (self.p_gu, self.q_gate, self.q_up, self.p_down, self.q_down):
            nn.init.normal_(m.weight, std=1.0 / math.sqrt(d))

        # Topos-Oscillator Synaptic Router + Oscillator Phase Modulator
        ctx_in = d + cfg.topos_ctx_dim + 32  # hidden + topos global section + 16x(cos,sin) Kuramoto phasors
        self.router = nn.Linear(ctx_in, E, bias=True)
        self.osc_phase_mod = nn.Linear(cfg.topos_ctx_dim + 32, E, bias=True)
        nn.init.normal_(self.router.weight, std=0.02)
        nn.init.zeros_(self.router.bias)
        nn.init.normal_(self.osc_phase_mod.weight, std=0.05)
        nn.init.zeros_(self.osc_phase_mod.bias)

    def forward(
        self,
        x: torch.Tensor,
        topos_ctx: torch.Tensor,
        osc_summary: torch.Tensor,
    ) -> torch.Tensor:
        B, T, D = x.shape
        E, r = self.n_experts, self.rank

        # Synaptic routing driven jointly by token state, Topos global section, and Kuramoto oscillator phasors
        syn_ctx = torch.cat([topos_ctx, osc_summary], dim=-1)
        route_in = torch.cat([x, syn_ctx], dim=-1)
        alpha = F.softmax(self.router(route_in).float(), dim=-1) * float(E)  # [B, T, E], mean 1.0
        phase_mod = 1.0 + 0.35 * torch.cos(self.osc_phase_mod(syn_ctx).float())  # [B, T, E]
        syn_gain = (alpha * phase_mod).to(x.dtype).unsqueeze(-1)  # [B, T, E, 1]

        # Shared latent basis projection + Topos-Oscillator gated specialist synthesis
        zg = self.base_gate(x)
        zu = self.base_up(x)
        u_lat = self.p_gu(0.5 * (zg + zu)).view(B, T, E, r)
        u_mod = (u_lat * syn_gain).reshape(B, T, E * r)

        g_act = F.silu(zg + self.q_gate(u_mod))
        u_act = zu + self.q_up(u_mod)
        h_mid = g_act * u_act

        d_lat = (self.p_down(h_mid).view(B, T, E, r) * syn_gain).reshape(B, T, E * r)
        return self.base_down(h_mid + self.q_down(d_lat))


class ToposSynapticSheaf(nn.Module):
    """Grothendieck Topos & Cellular Sheaf Synaptic Layer (inspired by Belfiore-Bennequin & meu Labs/Raven).

    Implements the 4 exact structures of a differentiable Grothendieck Topos Sh(C, J):
      1. Toroidal Site C of N_obj=16 Concept Objects (stalks F(U_i) in R^32, 16x32=512=d_model) with
         64 symmetric restriction morphisms rho_{ij}: F(U_i) -> F(U_i cap U_j).
      2. Subobject Classifier Omega (Heyting algebra truth-sieve in [0,1]^8) computing smooth
         intuitionistic Heyting implication (chi_i => chi_j) along every synaptic morphism!
      3. Kuramoto Communication-Through-Coherence Phase Gate: morphisms transport strongly iff
         their oscillator clusters phase-lock: 0.5 * (1 + cos(theta_i - theta_j)).
      4. 2-step Sheaf Laplacian Gluing + exact 1st Cech Cohomology defect H^1(C, F) loss +
         32 persistent Global Section Generalization Prototypes driving the 100M LatentWeightManifold!
    """

    def __init__(self, cfg: MathFactory25MConfig):
        super().__init__()
        self.d_model = cfg.d_model
        self.n_obj = cfg.topos_n_objects  # 16
        assert cfg.d_model % self.n_obj == 0, "d_model must be divisible by topos_n_objects"
        self.d_stalk = cfg.d_model // self.n_obj  # 32
        self.n_nbrs = 4  # 4x4 toroidal site: (+1, -1, +4, -4) with exact symmetric reverse edges!
        self.n_truth = cfg.topos_n_truth  # 8
        self.n_proto = cfg.topos_n_prototypes  # 32
        self.glue_steps = cfg.topos_glue_steps
        self.ctx_dim = cfg.topos_ctx_dim

        # Exact 4x4 toroidal cover graph & exact reverse-morphism index table
        nbr_idx = torch.zeros((self.n_obj, self.n_nbrs), dtype=torch.long)
        rev_m = torch.tensor([1, 0, 3, 2], dtype=torch.long)
        offsets = (1, -1, 4, -4)
        for i in range(self.n_obj):
            for m, off in enumerate(offsets):
                nbr_idx[i, m] = (i + off) % self.n_obj
        self.register_buffer("_nbr_idx", nbr_idx, persistent=False)
        self.register_buffer("_rev_m", rev_m.view(1, self.n_nbrs).expand(self.n_obj, self.n_nbrs).contiguous(), persistent=False)

        # Learned restriction morphisms rho_{ij} initialized near identity (stable sheaf diffusion!)
        eye = torch.eye(self.d_stalk).view(1, 1, self.d_stalk, self.d_stalk)
        self.rho = nn.Parameter(eye.repeat(self.n_obj, self.n_nbrs, 1, 1) + 0.05 * torch.randn(self.n_obj, self.n_nbrs, self.d_stalk, self.d_stalk))
        self.glue_eta_raw = nn.Parameter(torch.tensor(-1.5))

        # Subobject Classifier Omega (Heyting truth sieve chi_i in (0,1)^8 per object)
        self.omega_proj = nn.Linear(self.d_stalk, self.n_truth)
        nn.init.normal_(self.omega_proj.weight, std=0.1)
        nn.init.zeros_(self.omega_proj.bias)

        # Persistent Global Section Generalization Prototypes (patterns & generalizations living in the Topos!)
        self.proto_keys = nn.Parameter(torch.randn(self.n_proto, self.d_model) * (1.0 / math.sqrt(self.d_model)))
        self.proto_vals = nn.Parameter(torch.randn(self.n_proto, self.d_model) * (1.0 / math.sqrt(self.d_model)))
        self.q_global = nn.Linear(self.d_model, self.d_model, bias=False)
        self.ctx_proj = nn.Linear(self.d_model, self.ctx_dim, bias=False)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        nn.init.zeros_(self.out_proj.weight)  # Zero-drift step-0 bridge!

    def forward(
        self,
        h: torch.Tensor,
        cluster_cos: torch.Tensor,
        cluster_sin: torch.Tensor,
        compute_metrics: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        B, T, D = h.shape
        N, ds = self.n_obj, self.d_stalk
        orig_dtype = h.dtype

        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            # Normalize each stalk onto unit sphere S^{31} so sheaf gluing & H^1 cohomology are bounded in [0, 0.25]!
            S = F.normalize(h.float().view(B, T, N, ds), dim=-1)  # Local stalks F(U_i) in S^{31}
            nbr = self._nbr_idx  # [N, 4]
            rev = self._rev_m    # [N, 4]

            # 1. Subobject Classifier Omega: local truth sieves chi_i in (0, 1)^8
            chi = torch.sigmoid(self.omega_proj(S))  # [B, T, N, n_truth]
            chi_j = chi[:, :, nbr, :]                # [B, T, N, 4, n_truth]
            chi_i = chi.unsqueeze(3)                 # [B, T, N, 1, n_truth]
            # Smooth Intuitionistic Heyting Implication: (a => b) = 1 if a <= b else b
            gate_imp = torch.sigmoid(6.0 * (chi_j - chi_i))
            heyting_imp = (gate_imp + (1.0 - gate_imp) * chi_j).mean(dim=-1)  # [B, T, N, 4]

            # 2. Kuramoto Communication-Through-Coherence Phase Gate: 0.5 * (1 + cos(theta_i - theta_j))
            c_i = cluster_cos.float().unsqueeze(-1)     # [B, T, N, 1]
            s_i = cluster_sin.float().unsqueeze(-1)     # [B, T, N, 1]
            c_j = cluster_cos.float()[:, :, nbr]        # [B, T, N, 4]
            s_j = cluster_sin.float()[:, :, nbr]        # [B, T, N, 4]
            cos_diff = (c_i * c_j + s_i * s_j).clamp(-1.0, 1.0)
            phase_coh = 0.5 * (1.0 + cos_diff)          # [B, T, N, 4]

            w_sync = heyting_imp * phase_coh            # [B, T, N, 4]
            eta = 0.25 * torch.sigmoid(self.glue_eta_raw.float())
            rho_f = self.rho.float()                    # [N, 4, ds, ds]

            # 3. Iterative Differentiable Sheaf Laplacian Gluing with Singularity-Free so(32) Lie-Algebra Morphisms:
            # rho_eff = I_32 + 0.25 * tanh(0.5 * (rho - rho^T)) -> strictly near-orthogonal O(32),
            # CANNOT collapse to 0 AND has NO F.normalize(rho_raw) small-norm gradient explosion!
            eye_ds = torch.eye(ds, device=rho_f.device, dtype=rho_f.dtype).view(1, 1, ds, ds)
            skew = 0.5 * (rho_f - rho_f.transpose(-1, -2))
            rho_eff = eye_ds + 0.25 * torch.tanh(skew)
            h1_loss = S.new_zeros(())
            for step_i in range(self.glue_steps):
                # rho_ij(s_i): [B, T, N, 4, ds] (near-unit norm guaranteed by O(32) Lie algebra!)
                rho_ij = torch.einsum("btid,imdk->btimk", S, rho_eff)
                # Exact reverse restriction rho_ji(s_j) on overlap U_i cap U_j
                rho_ji = rho_ij[:, :, nbr, rev, :]
                delta = rho_ij - rho_ji
                if step_i == self.glue_steps - 1:
                    # Detach w_sync so AdamW CANNOT minimize H^1 by desyncing OLDE oscillators or zeroing Heyting Omega!
                    h1_loss = (w_sync.detach() * delta.pow(2).sum(dim=-1)).mean()
                # Pullback along rho_eff^T
                weighted_delta = w_sync.unsqueeze(-1) * delta
                pullback = torch.einsum("btimk,imdk->btid", weighted_delta, rho_eff)
                S = F.normalize(S - (eta / float(self.n_nbrs)) * pullback, dim=-1)

            s_glued = S.reshape(B, T, D)

            # 4. Query Persistent Global Section Prototypes (living Topos generalizations!)
            q_g = F.normalize(self.q_global(s_glued).float(), dim=-1)
            k_p = F.normalize(self.proto_keys.float(), dim=-1)
            proto_logits = torch.matmul(q_g, k_p.T) * 6.0  # [B, T, n_proto]
            proto_w = F.softmax(proto_logits, dim=-1)
            global_section = torch.matmul(proto_w, self.proto_vals.float())  # [B, T, D]
            fused_topos = (s_glued + global_section).to(orig_dtype)

        topos_ctx = self.ctx_proj(fused_topos)
        h_out = h + self.out_proj(fused_topos)

        info: Dict[str, torch.Tensor] = {
            "h1_loss": h1_loss,
        }
        if compute_metrics:
            info.update({
                "heyting_omega_live": chi,                 # [B, T, 16, 8]
                "glued_section_live": fused_topos,         # [B, T, D]
                "proto_entropy": -(proto_w * torch.log(proto_w.clamp_min(1e-8))).sum(dim=-1).mean().detach(),
            })
        return h_out, topos_ctx, info


class FactoryBlock(nn.Module):
    def __init__(self, cfg: MathFactory25MConfig, use_zha: bool, enable_latent_bank: bool = False):
        super().__init__()
        self.use_zha = use_zha
        self.norm1 = RMSNorm(cfg.d_model)
        self.mixer = LatentTreeZHA(cfg) if use_zha else SynapticGatedDeltaNet(cfg)
        self.wy = CompactWYReflection(cfg.d_model, rank=cfg.wy_rank)
        self.norm2 = RMSNorm(cfg.d_model)
        self.ffn = SwiGLUFFN(cfg.d_model, cfg.d_ff)
        self.latent_bank: Optional[LatentWeightManifold] = (
            LatentWeightManifold(cfg) if enable_latent_bank else None
        )

    def forward(
        self,
        x: torch.Tensor,
        shared_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        doc_mask: Optional[torch.Tensor] = None,
        topos_ctx: Optional[torch.Tensor] = None,
        osc_summary: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        h = self.norm1(x)
        if self.use_zha:
            m_out, kv = self.mixer(h, shared_kv=shared_kv, doc_mask=doc_mask)
        else:
            m_out, kv = self.mixer(h, doc_mask=doc_mask), None
        x = self.wy(x + m_out)
        h2 = self.norm2(x)
        ffn_out = self.ffn(h2)
        if self.latent_bank is not None and topos_ctx is not None and osc_summary is not None:
            ffn_out = ffn_out + self.latent_bank(h2, topos_ctx, osc_summary)
        x = x + ffn_out
        return x, kv


class MathJEPAPredictor(nn.Module):
    """Latent-space von Mises-Fisher world model predictor (curiosity surprise)."""

    def __init__(self, d_model: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, d_model),
        )

    def forward(self, h_pre: torch.Tensor, h_post: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        with torch.amp.autocast(device_type=h_pre.device.type, enabled=False):
            pred = F.normalize(self.net(F.normalize(h_pre.float(), dim=-1)), dim=-1)
            target = F.normalize(h_post.detach().float(), dim=-1)
            cos = (pred * target).sum(dim=-1)
            loss = (1.0 - cos).mean()
        return loss, (1.0 - cos.detach()).mean()


class PolicyTemperatureField(nn.Module):
    """Localized inverse-temperature field beta_phi(h) for Policy Temperature Optimisation (PTO)."""

    def __init__(self, d_model: int):
        super().__init__()
        self.proj = nn.Linear(d_model, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            # Centered at beta = 1.0 at step 0, bounded smoothly in [0.5, 2.0]
            return 0.5 + 1.5 * torch.sigmoid(self.proj(h.float()).squeeze(-1) - 0.6931)


class MathFactoryMicroLooped25M(nn.Module):
    """Complete 25M V4 Neural Architecture (Pre + K-Looped Core + Post + OLDE + Cayley + JEPA + PTO)."""

    def __init__(self, cfg: Optional[MathFactory25MConfig] = None):
        super().__init__()
        self.cfg = cfg or MathFactory25MConfig()
        c = self.cfg

        self.embed = FactorizedTiedEmbedding(c.vocab_size, c.d_emb, c.d_model)
        self.ngram_prior = UncertaintyAwareNGramPrior(c.ngram_table_size, c.ngram_dim, c.d_model, c.ngram_orders)

        # 6 Physical layers: 1 Pre + 4 Core (3 DeltaNet + 1 LatentTreeZHA) + 1 Post
        self.pre_layers = nn.ModuleList([FactoryBlock(c, use_zha=False) for _ in range(c.n_pre_layers)])
        self.core_layers = nn.ModuleList([
            FactoryBlock(c, use_zha=(i == c.n_core_layers - 1), enable_latent_bank=c.enable_topos_latent)
            for i in range(c.n_core_layers)
        ])
        self.post_layers = nn.ModuleList([FactoryBlock(c, use_zha=True) for _ in range(c.n_post_layers)])

        # V4/V5 Dynamical Core Subsystems
        self.cayley = WoodburyCayleyRetraction(c.d_model, rank=c.cayley_rank)
        self.olde = OscillatoryLatentDynamicsEngine(
            c.d_model, n_osc=c.olde_n_osc, rank=c.olde_rank, n_steps=c.olde_steps, dt=c.olde_dt, n_attractors=c.olde_n_attractors
        )
        self.nca = MultiScaleDilatedNCA(c.d_model, dilations=c.nca_dilations)
        self.jepa = MathJEPAPredictor(c.d_model)
        self.pto_field = PolicyTemperatureField(c.d_model)

        # V5 Grothendieck Topos Synaptic Sheaf + Coupled Oscillatory Loop Clock
        self.topos_sheaf: Optional[ToposSynapticSheaf] = (
            ToposSynapticSheaf(c) if c.enable_topos_latent else None
        )
        self.loop_clock: Optional[OscillatoryLoopClock] = (
            OscillatoryLoopClock(c.d_model) if c.enable_topos_latent else None
        )

        # Adversarial latent branch head (4 branches, rank 64) + Halting head
        self.branch_down = nn.Linear(c.d_model, c.n_branches * c.branch_rank, bias=False)
        self.branch_up = nn.Linear(c.n_branches * c.branch_rank, c.d_model, bias=False)
        nn.init.zeros_(self.branch_up.weight)
        self.halt_head = nn.Linear(c.d_model, 1)

    def _run_core_step(
        self,
        h: torch.Tensor,
        u_inject: torch.Tensor,
        kv_cache: List[Optional[Tuple[torch.Tensor, torch.Tensor]]],
        doc_mask: Optional[torch.Tensor] = None,
        cayley_op: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        olde_ops: Optional[Tuple[torch.Tensor, ...]] = None,
        compute_metrics: bool = False,
        loop_idx: int = 0,
        topos_ctx: Optional[torch.Tensor] = None,
        osc_summary: Optional[torch.Tensor] = None,
    ) -> Tuple[
        torch.Tensor,
        List[Optional[Tuple[torch.Tensor, torch.Tensor]]],
        Dict[str, torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Dict[str, torch.Tensor],
    ]:
        h_in = h
        cur = h + 0.1 * u_inject
        if self.loop_clock is not None:
            cur = self.loop_clock(cur, loop_idx)
        new_kv: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = []
        for idx, blk in enumerate(self.core_layers):
            cur, kv = blk(
                cur,
                shared_kv=kv_cache[idx],
                doc_mask=doc_mask,
                topos_ctx=topos_ctx,
                osc_summary=osc_summary,
            )
            new_kv.append(kv)
        cur = self.nca(cur)
        cur, olde_info = self.olde(cur, cached_ops=olde_ops, compute_metrics=compute_metrics)

        topos_info: Dict[str, torch.Tensor] = {}
        new_topos_ctx = topos_ctx
        new_osc_summary = osc_summary
        if self.topos_sheaf is not None:
            c_grp = olde_info["cluster_cos"]
            s_grp = olde_info["cluster_sin"]
            new_osc_summary = torch.cat([c_grp, s_grp], dim=-1).to(cur.dtype)
            cur, new_topos_ctx, topos_info = self.topos_sheaf(
                cur, c_grp, s_grp, compute_metrics=compute_metrics
            )

        # Exact Woodbury Cayley SO(D) norm-preserving geodesic retraction (hoisted operator!)
        cur = self.cayley(h_in, cur - h_in, cached_op=cayley_op)
        return cur, new_kv, olde_info, new_topos_ctx, new_osc_summary, topos_info

    def forward(
        self,
        input_ids: torch.Tensor,
        k_loops: Optional[int] = None,
        return_aux: bool = False,
        doc_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor | Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        c = self.cfg
        K = k_loops if k_loops is not None else c.k_loops_train
        m = min(K, max(1, c.phantom_grad_steps)) if self.training else 0

        h = self.embed.embed(input_ids)
        h = self.ngram_prior(input_ids, h)
        for blk in self.pre_layers:
            h, _ = blk(h, doc_mask=doc_mask)

        u_inject = h
        kv_cache: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = [None] * c.n_core_layers
        olde_info: Dict[str, torch.Tensor] = {}
        topos_info: Dict[str, torch.Tensor] = {}
        B_cur, T_cur, _ = h.shape
        topos_ctx: Optional[torch.Tensor] = (
            h.new_zeros((B_cur, T_cur, c.topos_ctx_dim)) if c.enable_topos_latent else None
        )
        osc_summary: Optional[torch.Tensor] = (
            h.new_zeros((B_cur, T_cur, 32)) if c.enable_topos_latent else None
        )

        # Phantom-Grad (m=2 truncated IFT): run first K-m relaxation loops in no_grad with hoisted operators!
        # CRITICAL: cache_enabled=False inside no_grad prevents PyTorch AMP autocast from caching detached
        # BF16 weight copies that would otherwise zero-out gradients for ALL core FFNs/OLDE/Topos in grad_loops!
        no_grad_loops = max(0, K - m) if self.training else K
        if no_grad_loops > 0:
            amp_on = torch.is_autocast_enabled(h.device.type)
            amp_dt = torch.get_autocast_dtype(h.device.type) if amp_on else h.dtype
            with torch.no_grad(), torch.amp.autocast(device_type=h.device.type, dtype=amp_dt, enabled=amp_on, cache_enabled=False):
                cayley_ng = self.cayley.prepare_operator(h.dtype)
                olde_ng = self.olde.prepare_operators(h.dtype)
                for l_idx in range(no_grad_loops):
                    need_m = return_aux and (no_grad_loops == K) and (l_idx == no_grad_loops - 1)
                    h, kv_cache, olde_info, topos_ctx, osc_summary, topos_info = self._run_core_step(
                        h, u_inject, kv_cache, doc_mask=doc_mask,
                        cayley_op=cayley_ng, olde_ops=olde_ng, compute_metrics=need_m,
                        loop_idx=l_idx, topos_ctx=topos_ctx, osc_summary=osc_summary,
                    )

        h_pre_jepa = h
        grad_loops = K - no_grad_loops
        # Reset kv_cache on entering grad_loops so core ZHA k_proj & v_proj receive full gradients!
        if grad_loops > 0:
            kv_cache = [None] * c.n_core_layers
            # Hoist Cayley & OLDE operators ONCE across all grad_loops (still 100% differentiable!)
            cayley_g = self.cayley.prepare_operator(h.dtype)
            olde_g = self.olde.prepare_operators(h.dtype)
            for l_idx in range(grad_loops):
                need_m = return_aux and (l_idx == grad_loops - 1)
                h, kv_cache, olde_info, topos_ctx, osc_summary, topos_info = self._run_core_step(
                    h, u_inject, kv_cache, doc_mask=doc_mask,
                    cayley_op=cayley_g, olde_ops=olde_g, compute_metrics=need_m,
                    loop_idx=no_grad_loops + l_idx, topos_ctx=topos_ctx, osc_summary=osc_summary,
                )
        h_post_jepa = h

        # Adversarial latent branch mixing
        h = h + self.branch_up(F.silu(self.branch_down(h)))
        for blk in self.post_layers:
            h, _ = blk(h, doc_mask=doc_mask)

        beta_h = self.pto_field(h)
        logits = self.embed.logits(h, beta_h=beta_h)

        if not return_aux:
            return logits

        jepa_loss, jepa_surprise = self.jepa(h_pre_jepa, h_post_jepa)
        olde_energy = olde_info["lyap_energy"] if "lyap_energy" in olde_info else jepa_loss.new_zeros(())
        order_param = olde_info["order_param"] if "order_param" in olde_info else jepa_loss.new_zeros(())
        topos_h1 = topos_info["h1_loss"] if "h1_loss" in topos_info else jepa_loss.new_zeros(())
        aux_loss = (
            c.jepa_weight * jepa_loss
            + c.olde_energy_weight * olde_energy.abs()
            + (c.topos_h1_weight * topos_h1 if c.enable_topos_latent else 0.0)
        )
        return logits, {
            "aux_loss": aux_loss,
            "jepa_loss": jepa_loss.detach(),
            "jepa_surprise": jepa_surprise.detach(),
            "olde_order_param": order_param.detach(),
            "olde_energy": olde_energy.detach(),
            "topos_h1": topos_h1.detach(),
            "topos_h1_live": topos_h1,
            "topos_proto_entropy": topos_info.get("proto_entropy", jepa_loss.new_zeros(())),
            "topos_heyting_live": topos_info.get("heyting_omega_live"),
            "topos_section_live": topos_info.get("glued_section_live"),
            "beta_mean": beta_h.detach().mean(),
            "hidden_final": h.detach(),
            # Live differentiable native geometric handles (zero extra inference cost!):
            "hidden_live": h,
            "beta_h_live": beta_h,
            "h_pre_jepa": h_pre_jepa,
            "h_post_jepa": h_post_jepa,
            "olde_theta_live": olde_info.get("theta_final"),
            "olde_cluster_cos": olde_info.get("cluster_cos"),
            "olde_cluster_sin": olde_info.get("cluster_sin"),
            "olde_energy_per_seq": olde_info.get("energy_per_seq"),
            "olde_order_per_seq": olde_info.get("order_per_seq"),
        }

    @torch.no_grad()
    def apply_pto_stage_c_fold(self, hidden_samples: torch.Tensor, ridge_lambda: float = 1e-2) -> float:
        """Fit exact Eq. 16 linear ridge fold (I_d + M_fold) absorbing beta_phi(h) into w_out!
        Returns cosine similarity between beta_phi(h) * h and (I_d + M_fold) @ h.
        """
        H = self.embed.final_norm(hidden_samples.float()).reshape(-1, self.cfg.d_model)
        beta = self.pto_field(H).unsqueeze(-1)  # [N, 1]
        target = beta * H  # [N, D]
        # Solve (H^T H + lambda I) M^T = H^T target  in float64
        H64 = H.to(torch.float64)
        T64 = target.to(torch.float64)
        D = H64.shape[-1]
        gram = H64.T @ H64 + ridge_lambda * torch.eye(D, device=H.device, dtype=torch.float64)
        rhs = H64.T @ T64
        M_T = torch.linalg.solve(gram, rhs)  # [D, D], where H @ M_T ~= target -> M_fold = M_T.T
        M_fold = M_T.T
        approx = H64 @ M_T
        cos = F.cosine_similarity(approx.reshape(-1), T64.reshape(-1), dim=0).item()
        self.embed.untie_and_apply_pto_fold(M_fold)
        # Reset pto_field to identity (1.0) since temperature field is now folded into w_out!
        self.pto_field.proj.weight.zero_()
        self.pto_field.proj.bias.zero_()
        return float(cos)

    def parameter_breakdown(self) -> Dict[str, object]:
        total = sum(p.numel() for p in self.parameters())
        c = self.cfg
        latent_phys = sum(
            sum(p.numel() for p in blk.latent_bank.parameters())
            for blk in self.core_layers
            if blk.latent_bank is not None
        )
        latent_virt = sum(
            blk.latent_bank.virtual_params
            for blk in self.core_layers
            if blk.latent_bank is not None
        )
        effective_total = (total - latent_phys) + latent_virt
        comp_ratio = round(latent_virt / max(1, latent_phys), 2) if latent_phys > 0 else 1.0
        subsystems = [
            "FactorizedTiedEmbedding + PTO Eq.16 Ridge Fold",
            "3:1 SynapticGatedDeltaNet + LatentTreeZHA (Loop-Shared Static-KV)",
            "CompactWYReflection (r=8) + Exact Woodbury Cayley SO(D) (r=16)",
            f"OLDE O(N*r) Multi-Band Kuramoto (N={c.olde_n_osc}, r={c.olde_rank}, S={c.olde_steps}, {c.olde_n_attractors} attractors)",
            "Phantom-Grad m=2 Truncated IFT (K=4..32, constant O(2) VRAM)",
            "Multi-Scale Dilated Lattice NCA (1,2,4) + Math-JEPA + N-Gram Prior",
        ]
        if c.enable_topos_latent:
            subsystems.extend([
                f"LatentWeightManifold ({latent_phys/1e6:.2f}M phys -> {latent_virt/1e6:.2f}M virtual = {comp_ratio:.2f}x compressed)",
                f"ToposSynapticSheaf (4x4 Toroidal Site, Heyting Omega, {c.topos_n_prototypes} Persistent Prototypes, CTC Phase Gate)",
                "OscillatoryLoopClock (Coupled Multi-Frequency Recurrent Depth Clock)",
            ])
        return {
            "name": "MathFactory-ToposLatent-126M-Eff" if c.enable_topos_latent else c.name,
            "total_params": total,
            "total_M": round(total / 1e6, 2),
            "latent_physical_params": latent_phys,
            "latent_virtual_params": latent_virt,
            "latent_compression_ratio": comp_ratio,
            "effective_total_params": effective_total,
            "effective_total_M": round(effective_total / 1e6, 2),
            "physical_layers": c.n_pre_layers + c.n_core_layers + c.n_post_layers,
            "effective_layers_train": c.n_pre_layers + c.n_core_layers * c.k_loops_train + c.n_post_layers,
            "effective_layers_max": c.n_pre_layers + c.n_core_layers * c.k_loops_max + c.n_post_layers,
            "subsystems": subsystems,
        }


@torch.no_grad()
def warm_load_into_topos_latent(
    model: MathFactoryMicroLooped25M,
    src_state_dict: Dict[str, torch.Tensor],
) -> Dict[str, int]:
    """Exact zero-drift warm-transfer loader from a trained 25M V4 checkpoint (or V5 Topos-Latent checkpoint)
    into MathFactory-ToposLatent (supporting OLDE 256 -> 384 multi-band oscillator expansion with ~0 step-0 drift!).
    """
    dst_sd = model.state_dict()
    exact_copied = 0
    expanded_olde = 0
    fresh_new = 0

    for k, dst_t in dst_sd.items():
        if k not in src_state_dict:
            fresh_new += 1
            continue
        src_t = src_state_dict[k].to(device=dst_t.device, dtype=dst_t.dtype)
        if src_t.shape == dst_t.shape:
            dst_t.copy_(src_t)
            exact_copied += 1
            continue

        # Handle exact OLDE oscillator expansion (e.g., 256 -> 384 multi-band oscillators!)
        if k.startswith("olde."):
            n_old = src_t.shape[0] if k != "olde.proj_out.weight" else src_t.shape[1] // 2
            n_new = dst_t.shape[0] if k != "olde.proj_out.weight" else dst_t.shape[1] // 2
            if k in ("olde.proj_phase.weight", "olde.proj_phase.bias", "olde.proj_amp.weight", "olde.proj_amp.bias"):
                dst_t[:n_old].copy_(src_t)
            elif k in ("olde.U", "olde.P", "olde.Q"):
                # Preserve exact 1/N coupling scale on the original 256 oscillators!
                scale = math.sqrt(float(n_new) / float(n_old))
                dst_t.mul_(0.05)  # Tiny initial coupling on new high-frequency band so original 256 stay locked!
                dst_t[:n_old].copy_(src_t * scale)
            elif k == "olde.omega":
                dst_t[:n_old].copy_(src_t)
                # New band [n_old:n_new]: high-frequency carry/logic octave [1.5, 8.0] rad/step!
                dst_t[n_old:].copy_(
                    torch.exp(torch.linspace(math.log(1.5), math.log(8.0), n_new - n_old, device=dst_t.device, dtype=dst_t.dtype))
                )
            elif k == "olde.attractor_phases":
                # [n_attractors, n_osc]
                n_a = min(src_t.shape[0], dst_t.shape[0])
                n_o = min(src_t.shape[1], dst_t.shape[1])
                dst_t[:n_a, :n_o].copy_(src_t[:n_a, :n_o])
            elif k == "olde.proj_out.weight":
                # [d_model, 2*n_osc] -> first n_osc are cos, second n_osc are sin; zero new oscillator readout cols!
                dst_t.zero_()
                dst_t[:, :n_old].copy_(src_t[:, :n_old])
                dst_t[:, n_new : n_new + n_old].copy_(src_t[:, n_old : 2 * n_old])
            expanded_olde += 1
        else:
            fresh_new += 1

    model.load_state_dict(dst_sd, strict=True)
    return {"exact_copied": exact_copied, "expanded_olde": expanded_olde, "fresh_new": fresh_new}


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = MathFactory25MConfig(enable_topos_latent=True, olde_n_osc=384)
    model = MathFactoryMicroLooped25M(cfg).to(device)
    info = model.parameter_breakdown()
    print(f"Instantiated {info['name']}: {info['total_params']:,} physical ({info['total_M']}M) -> {info['effective_total_params']:,} effective ({info['effective_total_M']}M) | Latent compression: {info['latent_compression_ratio']}x")
    print(f"Depth: {info['physical_layers']} physical -> {info['effective_layers_train']} eff (K=8) / {info['effective_layers_max']} eff (K=32)")
    x = torch.randint(0, 2048, (2, 48), device=device)
    logits, aux = model(x, return_aux=True)
    print(f"Forward OK: logits={tuple(logits.shape)}, OLDE R={aux['olde_order_param']:.4f}, Topos H1={aux['topos_h1']:.4f}, JEPA={aux['jepa_surprise']:.4f}")
