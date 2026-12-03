#!/usr/bin/env python3
"""
MathFactory Native Geometric Data Formats & Compiler (v1.0)
===========================================================
Compiles symbolic & numerical mathematics into 4 native binary tensor formats
aligned 1-to-1 with MathFactory-MicroLooped-25M's V4 architecture:

  1. `.ls`   (MFLS v1) — Latent-Space Trajectories & Operator Morphisms:
                         Exact mathematical invariant vectors on S^{d-1} (parity, residues mod
                         {2,3,4,5,7,11}, log-magnitude, sign, degree, operator class) +
                         problem->solution morphism pairs for Math-JEPA supervision.
  2. `.mf`   (MFMF v1) — Differentiable Manifold & Symmetry Atlas:
                         G-equivariant symmetry orbits (commutativity a+b=b+a, variable renaming
                         x<->t, scaling k*(ax+b=c), polyhedron duality V<->F, modular shifts
                         a == a+kp mod p) + SO(D) fixed-point contraction targets for Cayley/WY.
  3. `.ebr`  (MFEB v1) — Energy-Based Resonance & Spectral Frequency Format:
                         Exact circular Fourier / base-10 / prime-cycle phase targets on T^256
                         (inspired by Nanda/Gromov Fourier grokking) + contrastive true/false
                         energy wells (E(x, y+) < E(x, y-)) directly supervising OLDE Kuramoto!
  4. `.geom` (MFGM v1) — Information Geometry & Statistical Manifold Format:
                         Per-token target Shannon entropy H*(t) (sharp H*->0 on deterministic
                         digits/answers vs controlled H*>0 on reasoning steps) supervising PTO
                         beta_phi(h) + Fisher-Rao / Hellinger metric digit topology on Delta^{V-1}.

Binary Container Spec (shared across .ls / .mf / .ebr / .geom):
  [6 bytes MAGIC] [4 bytes uint32 header_len] [UTF-8 JSON header w/ SHA-256] [zlib-compressed payload]

CLI Usage:
  python trainer-cuda/math_native_formats.py compile --out-dir E:/epochal-math/data/native-math
  python trainer-cuda/math_native_formats.py inspect E:/epochal-math/data/native-math/math_resonance.ebr
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import random
import re
import struct
import time
import zlib
from fractions import Fraction
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from math_curriculum import (
    EPOCHAL_14_CANONICAL,
    MathDigitTokenizer,
    build_full_curriculum,
    generate_pretraining_expansion,
)

MAGIC_MAP = {
    "ls": b"MFLS\x01\x00",
    "mf": b"MFMF\x01\x00",
    "ebr": b"MFEB\x01\x00",
    "geom": b"MFGM\x01\x00",
    "topos": b"MFTP\x01\x00",
    "osc": b"MFOS\x01\x00",
}

TIER_TO_ID = {
    "arithmetic": 0,
    "number_theory": 1,
    "algebra": 2,
    "calculus": 3,
    "epochal_14": 4,
    "pretrain_exp": 5,
    "epochal_live": 4,
    "aime": 6,
    "gpqa": 7,
    "raven": 8,
}


# =============================================================================
# Binary Container I/O (.ls, .mf, .ebr, .geom)
# =============================================================================

def write_native_file(path: Path, fmt: str, metadata: Dict, arrays: Dict[str, np.ndarray]) -> Dict:
    """Serialize numpy tensor dictionary into a checksummed, compressed native binary format."""
    assert fmt in MAGIC_MAP, f"Unknown format: {fmt}"
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    raw_bytes = buf.getvalue()
    compressed = zlib.compress(raw_bytes, level=3)
    sha256 = hashlib.sha256(compressed).hexdigest()

    header = {
        "format": f".{fmt}",
        "version": 1,
        "sha256": sha256,
        "tensors": {k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in arrays.items()},
        "raw_bytes": len(raw_bytes),
        "compressed_bytes": len(compressed),
        **metadata,
    }
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(MAGIC_MAP[fmt])
        f.write(struct.pack("<I", len(header_bytes)))
        f.write(header_bytes)
        f.write(compressed)
    return header


def read_native_file(path: Path, verify_hash: bool = True) -> Tuple[Dict, Dict[str, np.ndarray]]:
    """Read and verify a .ls / .mf / .ebr / .geom binary dataset."""
    with open(path, "rb") as f:
        magic = f.read(6)
        if magic not in MAGIC_MAP.values():
            raise ValueError(f"Invalid native math file magic: {magic!r}")
        header_len = struct.unpack("<I", f.read(4))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
        compressed = f.read()

    if verify_hash:
        actual = hashlib.sha256(compressed).hexdigest()
        if actual != header["sha256"]:
            raise ValueError(f"SHA-256 mismatch in {path}: expected {header['sha256']}, got {actual}")

    raw = zlib.decompress(compressed)
    npz = np.load(io.BytesIO(raw))
    arrays = {k: npz[k] for k in npz.files}
    return header, arrays


# =============================================================================
# Mathematical Invariant & Spectral Feature Extractors
# =============================================================================

_INT_RE = re.compile(r"-?\d+")


def _extract_primary_int(text: str) -> Optional[int]:
    """Extract primary integer answer or key scalar from a math string."""
    nums = _INT_RE.findall(text)
    if not nums:
        return None
    try:
        return int(nums[-1])
    except Exception:
        return None


def compute_latent_invariant_vector(prompt: str, answer: str, tier: str, dim: int = 64) -> np.ndarray:
    """Compile a mathematical problem+answer into an exact 64-D unit-normalized invariant vector
    for `.ls` Latent-Space supervision:
      [0..5]   Domain one-hot (Arith, NT, Alg, Calc, Epochal, Pretrain)
      [6..9]   Sign, zero-flag, log1p(|val|)/10, is-rational/symbolic
      [10..31] Exact modular residues (cos/sin of 2*pi*val/m) for m in {2,3,4,5,7,10,11,13,16,17,19}
      [32..47] Multi-scale base-10 digit place features (ones/tens/hundreds/thousands cos/sin)
      [48..63] Operator & structural flags (+,-,*,/,^,mod,gcd,d/dx,int,sum,pi,sqrt,sin,ln,log,inf)
    """
    v = np.zeros(dim, dtype=np.float32)
    tid = TIER_TO_ID.get(tier, 5)
    v[min(tid, 5)] = 1.0

    val = _extract_primary_int(answer)
    if val is not None:
        v[6] = 1.0 if val > 0 else (-1.0 if val < 0 else 0.0)
        v[7] = 1.0 if val == 0 else 0.0
        v[8] = math.log1p(abs(val)) / 10.0
        v[9] = 1.0
        moduli = [2, 3, 4, 5, 7, 10, 11, 13, 16, 17, 19]
        for idx, m in enumerate(moduli):
            ang = 2.0 * math.pi * (val % m) / m
            v[10 + 2 * idx] = math.cos(ang)
            v[11 + 2 * idx] = math.sin(ang)
        av = abs(val)
        for p_idx, scale in enumerate([1, 10, 100, 1000, 10000, 100000, 2, 100]):
            d_val = (av // scale) % 10
            ang = 2.0 * math.pi * d_val / 10.0
            v[32 + 2 * p_idx] = math.cos(ang)
            v[33 + 2 * p_idx] = math.sin(ang)

    combo = (prompt + " " + answer).lower()
    ops = [
        "+", "-", "*", "/", "^", "mod", "gcd", "differentiate",
        "integral", "sum", "pi", "sqrt", "sin", "ln", "log", "inf",
    ]
    for idx, op in enumerate(ops):
        if op in combo:
            v[48 + idx] = 1.0

    norm = float(np.linalg.norm(v)) + 1e-8
    return (v / norm).astype(np.float16)


def compute_torus_phase_spectrum(prompt: str, answer: str, tier: str, n_osc: int = 256) -> np.ndarray:
    """Compile a mathematical object into an exact phase vector theta* in [-pi, pi]^256
    for `.ebr` OLDE Kuramoto torus supervision (T^256):
      - Osc   0..63  : Prime-modular roots of unity (2*pi*k*val/p) for p in {2,3,5,7,11,13,17,19}
      - Osc  64..127 : Base-10 carry-clock harmonics (ones, tens, hundreds, thousands)
      - Osc 128..191 : Operator & domain spectral harmonic band (unique phase signature per math law)
      - Osc 192..255 : Input-output coupling difference phases (input nums vs answer num!)
    """
    theta = np.zeros(n_osc, dtype=np.float32)
    ans_val = _extract_primary_int(answer)
    p_nums = [int(x) for x in _INT_RE.findall(prompt)[:4]]
    a_val = ans_val if ans_val is not None else (sum(ord(c) for c in answer) % 997)

    # Band 1: Prime modular Fourier spectrum (0..63) -> exact circular grokking representation!
    primes = [2, 3, 5, 7, 11, 13, 17, 19]
    idx = 0
    for p in primes:
        for k in range(1, 9):
            ang = ((2.0 * math.pi * k * (a_val % p)) / p) % (2.0 * math.pi) - math.pi
            theta[idx] = ang
            idx += 1

    # Band 2: Base-10 carry-clock harmonics (64..127)
    av = abs(a_val)
    for place_idx, div in enumerate([1, 10, 100, 1000]):
        digit = (av // div) % 10
        for h_k in range(1, 17):
            ang = ((2.0 * math.pi * h_k * digit) / 10.0) % (2.0 * math.pi) - math.pi
            theta[64 + place_idx * 16 + (h_k - 1)] = ang

    # Band 3: Mathematical domain & symbolic law resonance signature (128..191)
    tid = TIER_TO_ID.get(tier, 5)
    base_freq = (tid + 1) * 0.45
    sym_hash = sum((i + 1) * ord(c) for i, c in enumerate(answer[:24])) % 360
    for j in range(64):
        ang = ((base_freq * (j + 1) + sym_hash * 0.01745) % (2.0 * math.pi)) - math.pi
        theta[128 + j] = ang

    # Band 4: Input->Output relational phase shift (192..255)
    p_sum = sum(p_nums) if p_nums else 0
    p_diff = (p_nums[0] - p_nums[1]) if len(p_nums) >= 2 else p_sum
    for j in range(64):
        freq = (j + 1) / 64.0
        val_rel = (a_val - p_sum) if j < 32 else (a_val - p_diff)
        ang = ((2.0 * math.pi * freq * (val_rel % 64)) % (2.0 * math.pi)) - math.pi
        theta[192 + j] = ang

    return theta.astype(np.float16)


# =============================================================================
# Compilers for All 4 Native Formats (.ls, .mf, .ebr, .geom)
# =============================================================================

def compile_ls_dataset(
    items: List[Dict],
    tokenizer: MathDigitTokenizer,
    out_path: Path,
    max_len: int = 192,
    limit: int = 24000,
) -> Dict:
    """Compile `.ls` (Latent-Space Trajectories & Operator Morphisms)."""
    subset = items[:limit]
    N = len(subset)
    seq_ids = np.zeros((N, max_len), dtype=np.int32)
    prompt_lens = np.zeros((N,), dtype=np.int16)
    seq_lens = np.zeros((N,), dtype=np.int16)
    invariants = np.zeros((N, 64), dtype=np.float16)
    tier_ids = np.zeros((N,), dtype=np.int8)

    for i, it in enumerate(subset):
        p_ids = tokenizer.encode(f"<PROMPT>{it['prompt']}\n", max_len=96, add_eos=False)
        f_ids = tokenizer.encode(it["fullText"], max_len=max_len, add_eos=True)
        L = len(f_ids)
        seq_ids[i, :L] = f_ids
        prompt_lens[i] = len(p_ids)
        seq_lens[i] = L
        invariants[i] = compute_latent_invariant_vector(it["prompt"], it.get("answer", ""), it.get("tier", "pretrain_exp"))
        tier_ids[i] = TIER_TO_ID.get(it.get("tier", "pretrain_exp"), 5)

    return write_native_file(
        out_path,
        "ls",
        metadata={
            "description": "Latent-Space Mathematical Trajectories & 64-D Operator Invariants on S^{d-1}",
            "num_samples": N,
            "latent_dim": 64,
            "max_len": max_len,
            "vocab_size": len(tokenizer.id2tok),
        },
        arrays={
            "seq_ids": seq_ids,
            "prompt_lens": prompt_lens,
            "seq_lens": seq_lens,
            "invariants": invariants,
            "tier_ids": tier_ids,
        },
    )


def compile_mf_dataset(
    tokenizer: MathDigitTokenizer,
    out_path: Path,
    exclude_prompts: set,
    max_len: int = 160,
    n_orbits: int = 6000,
    seed: int = 31415,
) -> Dict:
    """Compile `.mf` (Differentiable Manifold Symmetry Orbits & G-Equivariant Pairs).
    Each entry is a mathematically EQUIVALENT pair (x_a, x_b = g * x_a) under an exact symmetry group G:
      0 = Additive Commutativity        (a + b  <->  b + a)
      1 = Multiplicative Commutativity  (a * b  <->  b * a)
      2 = GCD Symmetry                  (gcd(a,b) <-> gcd(b,a))
      3 = Linear Equation Scaling       (ax+b=c <-> 2ax+2b=2c)
      4 = Polyhedron V<->F Duality      (V=v, F=f <-> V=f, F=v -> same E!)
      5 = Modular Shift Invariance      (a*x=b mod p <-> (a+p)*x=b+p mod p)
      6 = Derivative Variable Renaming  (f(x) <-> g(t) -> same symbolic coefficients!)
      7 = Quadratic Factor Commutativity (x^2+bx+c=0 <-> (x-r1)(x-r2)=0)
    Forces Cayley SO(D) + WY reflections to map symmetry orbits onto identical fixed-point attractors!
    """
    rng = random.Random(seed)
    seq_a = np.zeros((n_orbits, max_len), dtype=np.int32)
    seq_b = np.zeros((n_orbits, max_len), dtype=np.int32)
    plen_a = np.zeros((n_orbits,), dtype=np.int16)
    plen_b = np.zeros((n_orbits,), dtype=np.int16)
    len_a = np.zeros((n_orbits,), dtype=np.int16)
    len_b = np.zeros((n_orbits,), dtype=np.int16)
    group_id = np.zeros((n_orbits,), dtype=np.int8)

    count = 0
    while count < n_orbits:
        g = count % 7
        if g == 0:
            a, b = rng.randint(15, 950), rng.randint(15, 950)
            if a == b:
                continue
            pa, pb = f"Compute {a} + {b}.", f"Compute {b} + {a}."
            ans = str(a + b)
            ta = f"By commutativity of addition, {a} + {b} = {ans}."
            tb = f"By commutativity of addition, {b} + {a} = {ans}."
        elif g == 1:
            a, b = rng.randint(11, 89), rng.randint(4, 49)
            if a == b:
                continue
            pa, pb = f"Compute {a} * {b}.", f"Compute {b} * {a}."
            ans = str(a * b)
            ta = f"Distribute {a} * {b} = {ans}."
            tb = f"By commutativity of multiplication, {b} * {a} = {ans}."
        elif g == 2:
            base = rng.choice([2, 3, 4, 5, 6, 7, 8, 9, 12, 14])
            a, b = base * rng.randint(2, 22), base * rng.randint(2, 22)
            if a == b:
                continue
            pa, pb = f"Find gcd({a}, {b}).", f"Find gcd({b}, {a})."
            ans = str(math.gcd(a, b))
            ta = f"Euclidean algorithm gives gcd({a}, {b}) = {ans}."
            tb = f"By symmetry of gcd, gcd({b}, {a}) = {ans}."
        elif g == 3:
            a = rng.randint(2, 15)
            x = rng.randint(-12, 20)
            b = rng.randint(-20, 20)
            c = a * x + b
            k = rng.choice([2, 3])
            sb = f"+ {b}" if b >= 0 else f"- {-b}"
            skb = f"+ {k*b}" if k * b >= 0 else f"- {-k*b}"
            pa = f"Solve {a}*x {sb} = {c} for x."
            pb = f"Solve {k*a}*x {skb} = {k*c} for x."
            ans = f"x = {x}"
            ta = f"Isolate x: {a}*x = {c - b} -> x = {x}."
            tb = f"Divide scaled equation by {k}: {a}*x = {c - b} -> x = {x}."
        elif g == 4:
            v1, f1 = rng.randint(4, 28), rng.randint(4, 28)
            if v1 == f1:
                continue
            e = v1 + f1 - 2
            pa = f"A convex polyhedron has V = {v1} vertices and F = {f1} faces. How many edges E does it have?"
            pb = f"A convex polyhedron has V = {f1} vertices and F = {v1} faces. How many edges E does it have?"
            ans = str(e)
            ta = f"Euler formula V - E + F = 2 -> E = {v1} + {f1} - 2 = {e}."
            tb = f"Dual polyhedron preserves E = V + F - 2 = {f1} + {v1} - 2 = {e}."
        elif g == 5:
            p = rng.choice([5, 7, 11, 13, 17, 19])
            a = rng.randint(1, p - 1)
            b = rng.randint(1, p - 1)
            inv_a = pow(a, p - 2, p)
            x = (b * inv_a) % p
            pa = f"Solve {a}*x = {b} (mod {p})."
            pb = f"Solve {a + p}*x = {b + p} (mod {p})."
            ans = f"x = {x}"
            ta = f"Fermat inverse {a}^(-1) = {inv_a} (mod {p}) -> x = {b}*{inv_a} mod {p} = {x}."
            tb = f"Reduce mod {p}: {a}*x = {b} (mod {p}) -> x = {x}."
        else:
            a, n = rng.randint(2, 12), rng.randint(2, 6)
            b, m = rng.randint(2, 12), rng.randint(1, n - 1)
            c = rng.randint(1, 18)
            pa = f"Differentiate f(x) = {a}*x^{n} + {b}*x^{m} + {c} with respect to x."
            pb = f"Differentiate g(x) = {b}*x^{m} + {a}*x^{n} + {c} with respect to x."
            t1 = f"{a*n}*x" if n - 1 == 1 else f"{a*n}*x^{n-1}"
            t2 = f"{b*m}" if m - 1 == 0 else (f"{b*m}*x" if m - 1 == 1 else f"{b*m}*x^{m-1}")
            ans = f"{t1} + {t2}"
            ta = f"Power rule: d/dx({a}*x^{n}) = {t1}, d/dx({b}*x^{m}) = {t2}, d/dx({c}) = 0."
            tb = f"Termwise linearity of d/dx gives {t1} + {t2}."

        if pa in exclude_prompts or pb in exclude_prompts:
            continue

        fa = f"<PROMPT>{pa}\n<THOUGHT>{ta}</THOUGHT>\n<ANSWER>{ans}</ANSWER>"
        fb = f"<PROMPT>{pb}\n<THOUGHT>{tb}</THOUGHT>\n<ANSWER>{ans}</ANSWER>"
        pia = tokenizer.encode(f"<PROMPT>{pa}\n", max_len=88, add_eos=False)
        pib = tokenizer.encode(f"<PROMPT>{pb}\n", max_len=88, add_eos=False)
        fia = tokenizer.encode(fa, max_len=max_len, add_eos=True)
        fib = tokenizer.encode(fb, max_len=max_len, add_eos=True)

        seq_a[count, : len(fia)] = fia
        seq_b[count, : len(fib)] = fib
        plen_a[count] = len(pia)
        plen_b[count] = len(pib)
        len_a[count] = len(fia)
        len_b[count] = len(fib)
        group_id[count] = g
        count += 1

    return write_native_file(
        out_path,
        "mf",
        metadata={
            "description": "Differentiable Manifold G-Equivariant Symmetry Atlas for Cayley SO(D) & WY Contraction",
            "num_orbits": n_orbits,
            "symmetry_groups": [
                "add_commutativity", "mul_commutativity", "gcd_symmetry",
                "linear_scaling", "polyhedron_duality", "mod_shift_invariance", "derivative_linearity",
            ],
            "max_len": max_len,
        },
        arrays={
            "seq_a": seq_a,
            "seq_b": seq_b,
            "plen_a": plen_a,
            "plen_b": plen_b,
            "len_a": len_a,
            "len_b": len_b,
            "group_id": group_id,
        },
    )


def _corrupt_answer(ans: str, rng: random.Random) -> str:
    """Create a realistic hard-negative math error (off-by-1, wrong carry, wrong sign, wrong denom)."""
    nums = list(_INT_RE.finditer(ans))
    if nums:
        m = rng.choice(nums)
        val = int(m.group(0))
        delta = rng.choice([-10, -3, -2, -1, 1, 2, 3, 10])
        new_val = val + delta
        return ans[: m.start()] + str(new_val) + ans[m.end() :]
    return ans + " + 1"


def compile_ebr_dataset(
    items: List[Dict],
    tokenizer: MathDigitTokenizer,
    out_path: Path,
    max_len: int = 176,
    n_samples: int = 8000,
    seed: int = 27182,
) -> Dict:
    """Compile `.ebr` (Energy-Based Resonance & Spectral Frequency Torus Dataset on T^256).
    Pairs every true mathematical derivation with:
      1. Exact target Kuramoto torus phase spectrum theta* in [-pi, pi]^256 (prime roots of unity + base-10 clocks!)
      2. A hard-negative corrupted derivation (off-by-1 / carry error / sign flip) so OLDE Lyapunov energy
         learns E(x, y+) + margin < E(x, y-) and higher phase sync R(y+) > R(y-)!
    """
    rng = random.Random(seed)
    pool = [it for it in items if it.get("answer")]
    rng.shuffle(pool)
    subset = pool[:n_samples]
    N = len(subset)

    pos_ids = np.zeros((N, max_len), dtype=np.int32)
    neg_ids = np.zeros((N, max_len), dtype=np.int32)
    plens = np.zeros((N,), dtype=np.int16)
    pos_lens = np.zeros((N,), dtype=np.int16)
    neg_lens = np.zeros((N,), dtype=np.int16)
    target_phases = np.zeros((N, 256), dtype=np.float16)

    for i, it in enumerate(subset):
        prompt = it["prompt"]
        ans = it["answer"]
        wrong_ans = _corrupt_answer(ans, rng)
        thought = it.get("thought", "")
        neg_thought = _corrupt_answer(thought, rng) if thought else "Approximate guess."

        pos_txt = it["fullText"]
        neg_txt = f"<PROMPT>{prompt}\n<THOUGHT>{neg_thought}</THOUGHT>\n<ANSWER>{wrong_ans}</ANSWER>"

        p_ids = tokenizer.encode(f"<PROMPT>{prompt}\n", max_len=88, add_eos=False)
        pos_enc = tokenizer.encode(pos_txt, max_len=max_len, add_eos=True)
        neg_enc = tokenizer.encode(neg_txt, max_len=max_len, add_eos=True)

        pos_ids[i, : len(pos_enc)] = pos_enc
        neg_ids[i, : len(neg_enc)] = neg_enc
        plens[i] = len(p_ids)
        pos_lens[i] = len(pos_enc)
        neg_lens[i] = len(neg_enc)
        target_phases[i] = compute_torus_phase_spectrum(prompt, ans, it.get("tier", "pretrain_exp"), n_osc=256)

    return write_native_file(
        out_path,
        "ebr",
        metadata={
            "description": "Energy-Based Resonance & Spectral Frequency Dataset on T^256 for OLDE Kuramoto",
            "num_pairs": N,
            "n_oscillators": 256,
            "bands": ["prime_roots_of_unity(0..63)", "base10_carry_clocks(64..127)", "law_harmonics(128..191)", "io_phase_coupling(192..255)"],
            "max_len": max_len,
        },
        arrays={
            "pos_ids": pos_ids,
            "neg_ids": neg_ids,
            "plens": plens,
            "pos_lens": pos_lens,
            "neg_lens": neg_lens,
            "target_phases": target_phases,
        },
    )


def compile_geom_dataset(
    items: List[Dict],
    tokenizer: MathDigitTokenizer,
    out_path: Path,
    max_len: int = 192,
    n_samples: int = 12000,
    seed: int = 16180,
) -> Dict:
    """Compile `.geom` (Information Geometry & Statistical Manifold Dataset on Delta^{V-1}).
    Stores exact per-token information-geometric targets:
      - `target_beta[i, t]`: ideal Policy Temperature inverse-temperature beta*(t) in [0.7, 1.8]:
            * High beta* (1.65) on deterministic final `<ANSWER>` & numeric digit tokens (zero-entropy Dirac!)
            * Medium beta* (1.20) on intermediate equation numbers / operators
            * Gentle beta* (0.85) on natural-language reasoning transitions (prevents overconfident drift!)
      - `token_weight[i, t]`: Fisher-information importance weight (2.5x weight on `<ANSWER>` & digit tokens!)
    """
    rng = random.Random(seed)
    pool = list(items)
    rng.shuffle(pool)
    subset = pool[:n_samples]
    N = len(subset)

    digit_ids = {tokenizer.tok2id[d] for d in "0123456789" if d in tokenizer.tok2id}
    ans_open = tokenizer.tok2id.get("<ANSWER>", -1)
    ans_close = tokenizer.tok2id.get("</ANSWER>", -1)

    seq_ids = np.zeros((N, max_len), dtype=np.int32)
    prompt_lens = np.zeros((N,), dtype=np.int16)
    seq_lens = np.zeros((N,), dtype=np.int16)
    target_beta = np.ones((N, max_len), dtype=np.float16)
    fisher_weight = np.ones((N, max_len), dtype=np.float16)

    for i, it in enumerate(subset):
        p_ids = tokenizer.encode(f"<PROMPT>{it['prompt']}\n", max_len=96, add_eos=False)
        f_ids = tokenizer.encode(it["fullText"], max_len=max_len, add_eos=True)
        L = len(f_ids)
        seq_ids[i, :L] = f_ids
        prompt_lens[i] = len(p_ids)
        seq_lens[i] = L

        in_answer = False
        for t in range(L):
            tok = f_ids[t]
            if tok == ans_open:
                in_answer = True
            if in_answer:
                target_beta[i, t] = 1.65
                fisher_weight[i, t] = 2.6 if tok in digit_ids else 2.0
            elif tok in digit_ids:
                target_beta[i, t] = 1.45
                fisher_weight[i, t] = 1.8
            else:
                target_beta[i, t] = 0.90
                fisher_weight[i, t] = 1.0
            if tok == ans_close:
                in_answer = False

    return write_native_file(
        out_path,
        "geom",
        metadata={
            "description": "Information Geometry Statistical Manifold Dataset (Fisher-Rao Weights + PTO beta*(t) Profiles)",
            "num_samples": N,
            "digit_token_ids": sorted(digit_ids),
            "max_len": max_len,
        },
        arrays={
            "seq_ids": seq_ids,
            "prompt_lens": prompt_lens,
            "seq_lens": seq_lens,
            "target_beta": target_beta,
            "fisher_weight": fisher_weight,
        },
    )


def compute_heyting_truth_sieve(kind_idx: int, prompt: str, answer: str) -> np.ndarray:
    """Compile a structural mathematical/Raven object into an exact 16x8 Heyting truth-sieve matrix
    Omega(U_i) in [0, 1] across the 4x4 toroidal Grothendieck Site C:
      - 8 truth axioms: [linearity, cyclicity_mod, binary_xor_parity, permutation_latin,
                         multi_attr_product, crt_sheaf_gluing, functorial_scaling, exact_numeric_closure]
      - 16 local site objects U_0..U_15: smooth local-to-global truth grading on the 4x4 torus so
        adjacent covers satisfy exact intuitionistic Heyting implication (chi_i => chi_j)!
    """
    omega = np.full((16, 8), 0.15, dtype=np.float32)
    # Primary structural axiom active across all global sections
    primary = kind_idx % 8
    omega[:, primary] = 0.92
    # Secondary structural couplings (e.g., multi-attr activates both Latin + linear!)
    if primary == 3:
        omega[:, 0] = 0.78
        omega[:, 2] = 0.72
    elif primary == 5:
        omega[:, 0] = 0.75
        omega[:, 6] = 0.80
    elif primary == 6:
        omega[:, 1] = 0.82
    # Exact numeric closure truth value
    val = _extract_primary_int(answer)
    if val is not None:
        omega[:, 7] = 0.95
        # Local spatial modulation on the 4x4 torus from residues mod 4
        r_row = abs(val) % 4
        r_col = (abs(val) // 4) % 4
        for idx in range(16):
            rr, cc = divmod(idx, 4)
            dist = min(abs(rr - r_row), 4 - abs(rr - r_row)) + min(abs(cc - r_col), 4 - abs(cc - r_col))
            # Local sieve truth decays smoothly with toroidal distance from the active stalk!
            omega[idx, primary] = max(0.35, 0.95 - 0.12 * dist)
    return omega.astype(np.float16)


def compute_multiband_osc_targets(
    prompt: str, answer: str, tier: str, n_osc: int = 384
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Compile a mathematical/STEM/Raven derivation into exact 3-octave coupled oscillator targets
    for `.osc` (MFOS v1) supervising 384-band Kuramoto OLDE + Communication-Through-Coherence:
      - Band 0 [0:128]   (Slow Structural, omega in [0.01, 0.2]) : global law / Raven / physics domain phase
      - Band 1 [128:256] (Mid Reasoning,   omega in [0.2, 1.5])  : prime roots of unity + I/O relational phase
      - Band 2 [256:384] (Fast Carry/Logic,omega in [1.5, 8.0])  : exact base-10 carry clocks + MCQ choice lock
    Returns:
      - target_phases [384] in [-pi, pi] (fp16)
      - coherence_mat [16, 16] exact pairwise cluster phase-locking cos(bar_theta_i - bar_theta_j) (fp16)
      - target_order_R float in [0.75, 0.98]
    """
    theta = np.zeros(n_osc, dtype=np.float32)
    ans_val = _extract_primary_int(answer)
    p_nums = [int(x) for x in _INT_RE.findall(prompt)[:4]]
    a_val = ans_val if ans_val is not None else (sum((i + 1) * ord(c) for i, c in enumerate(answer[:16])) % 997)
    tid = TIER_TO_ID.get(tier, 5)

    # Band 0 [0..127]: Slow structural domain & theorem attractor phase signature
    base_f = (tid + 1) * 0.37
    sym_sig = (sum((i + 1) * ord(c) for i, c in enumerate(answer[:24])) % 360) * (math.pi / 180.0)
    for j in range(128):
        theta[j] = ((base_f * (j % 16 + 1) + sym_sig) % (2.0 * math.pi)) - math.pi

    # Band 1 [128..255]: Mid reasoning — prime modular Fourier roots (64) + I/O relational shifts (64)
    primes = [2, 3, 5, 7, 11, 13, 17, 19]
    idx = 128
    for p in primes:
        for k in range(1, 9):
            theta[idx] = ((2.0 * math.pi * k * (a_val % p) / p) % (2.0 * math.pi)) - math.pi
            idx += 1
    p_sum = sum(p_nums) if p_nums else 0
    p_diff = (p_nums[0] - p_nums[1]) if len(p_nums) >= 2 else p_sum
    for j in range(64):
        freq = (j + 1) / 32.0
        rel = (a_val - p_sum) if j < 32 else (a_val - p_diff)
        theta[192 + j] = ((2.0 * math.pi * freq * (rel % 64)) % (2.0 * math.pi)) - math.pi

    # Band 2 [256..383]: Fast carry/logic octave — base-10 carry clocks (64) + mod-4/option lock (64)
    av = abs(a_val)
    for place_idx, div in enumerate([1, 10, 100, 1000]):
        dig = (av // div) % 10
        for h_k in range(1, 17):
            theta[256 + place_idx * 16 + (h_k - 1)] = ((2.0 * math.pi * h_k * dig / 10.0) % (2.0 * math.pi)) - math.pi
    choice_code = {"A": 0, "B": 1, "C": 2, "D": 3}.get(answer.strip().upper(), av % 4)
    for j in range(64):
        theta[320 + j] = ((2.0 * math.pi * ((j % 4) + 1) * choice_code / 4.0) % (2.0 * math.pi)) - math.pi

    # Exact 16-cluster pairwise phase-locking coherence matrix cos(bar_theta_i - bar_theta_j)
    c_grp = np.cos(theta).reshape(16, n_osc // 16).mean(axis=-1)
    s_grp = np.sin(theta).reshape(16, n_osc // 16).mean(axis=-1)
    norms = np.sqrt(c_grp * c_grp + s_grp * s_grp) + 1e-6
    cu, su = c_grp / norms, s_grp / norms
    coh = np.clip(np.outer(cu, cu) + np.outer(su, su), -1.0, 1.0).astype(np.float16)
    target_r = 0.94 if ans_val is not None else 0.86
    return theta.astype(np.float16), coh, target_r


def compile_topos_dataset(
    tokenizer: MathDigitTokenizer,
    out_path: Path,
    exclude_prompts: set,
    max_len: int = 192,
    n_triples: int = 6000,
    seed: int = 271828,
) -> Dict:
    """Compile `.topos` (MFTP v1 — Grothendieck Topos & Sheaf-Gluing Dataset).
    Each entry is a structural morphism triple (view_a, view_b, glued_global) obeying the EXACT
    same abstract Raven/Topos law, plus its exact 16x8 Heyting subobject classifier truth sieve Omega!
    Directly supervises ToposSynapticSheaf restriction gluing, Heyting Omega, and persistent prototypes!
    """
    from raven_topos_gen import generate_topos_gluing_triples

    triples = generate_topos_gluing_triples(n_triples=n_triples, seed=seed, exclude_prompts=exclude_prompts)
    N = len(triples)
    seq_a = np.zeros((N, max_len), dtype=np.int32)
    seq_b = np.zeros((N, max_len), dtype=np.int32)
    seq_g = np.zeros((N, max_len), dtype=np.int32)
    plen_a = np.zeros((N,), dtype=np.int16)
    plen_b = np.zeros((N,), dtype=np.int16)
    plen_g = np.zeros((N,), dtype=np.int16)
    len_a = np.zeros((N,), dtype=np.int16)
    len_b = np.zeros((N,), dtype=np.int16)
    len_g = np.zeros((N,), dtype=np.int16)
    heyting_omega = np.zeros((N, 16, 8), dtype=np.float16)
    morphism_class = np.zeros((N,), dtype=np.int8)

    for i, tr in enumerate(triples):
        for it, s_arr, p_arr, l_arr in (
            (tr["view_a"], seq_a, plen_a, len_a),
            (tr["view_b"], seq_b, plen_b, len_b),
            (tr["glued"], seq_g, plen_g, len_g),
        ):
            p_ids = tokenizer.encode(f"<PROMPT>{it['prompt']}\n", max_len=140, add_eos=False)
            f_ids = tokenizer.encode(it["fullText"], max_len=max_len, add_eos=True)
            s_arr[i, : len(f_ids)] = f_ids
            p_arr[i] = len(p_ids)
            l_arr[i] = len(f_ids)
        heyting_omega[i] = compute_heyting_truth_sieve(tr["kind_idx"], tr["glued"]["prompt"], tr["glued"]["answer"])
        morphism_class[i] = tr["kind_idx"]

    return write_native_file(
        out_path,
        "topos",
        metadata={
            "description": "Grothendieck Topos & Raven Sheaf-Gluing Dataset (Morphism Triples + 16x8 Heyting Omega Sieves)",
            "num_triples": N,
            "site_objects": 16,
            "heyting_truth_dim": 8,
            "max_len": max_len,
        },
        arrays={
            "seq_a": seq_a,
            "seq_b": seq_b,
            "seq_g": seq_g,
            "plen_a": plen_a,
            "plen_b": plen_b,
            "plen_g": plen_g,
            "len_a": len_a,
            "len_b": len_b,
            "len_g": len_g,
            "heyting_omega": heyting_omega,
            "morphism_class": morphism_class,
        },
    )


def compile_osc_dataset(
    items: List[Dict],
    tokenizer: MathDigitTokenizer,
    out_path: Path,
    max_len: int = 224,
    n_samples: int = 12000,
    n_osc: int = 384,
    seed: int = 98765,
) -> Dict:
    """Compile `.osc` (MFOS v1 — Multi-Band Coupled Oscillator & Phase-Locking Dynamics Dataset on T^384).
    Directly supervises 3-octave Kuramoto OLDE phase locking, 16x16 Communication-Through-Coherence
    coupling matrices, and Kuramoto synchronization order parameter R* across Math, AIME, GPQA & Raven!
    """
    rng = random.Random(seed)
    pool = list(items)
    rng.shuffle(pool)
    subset = pool[:n_samples]
    N = len(subset)

    seq_ids = np.zeros((N, max_len), dtype=np.int32)
    prompt_lens = np.zeros((N,), dtype=np.int16)
    seq_lens = np.zeros((N,), dtype=np.int16)
    target_phases = np.zeros((N, n_osc), dtype=np.float16)
    coherence_mat = np.zeros((N, 16, 16), dtype=np.float16)
    sync_order = np.zeros((N,), dtype=np.float16)

    for i, it in enumerate(subset):
        p_ids = tokenizer.encode(f"<PROMPT>{it['prompt']}\n", max_len=156, add_eos=False)
        f_ids = tokenizer.encode(it["fullText"], max_len=max_len, add_eos=True)
        L = len(f_ids)
        seq_ids[i, :L] = f_ids
        prompt_lens[i] = len(p_ids)
        seq_lens[i] = L
        ph, coh, r_t = compute_multiband_osc_targets(it["prompt"], it.get("answer", ""), it.get("tier", "pretrain_exp"), n_osc=n_osc)
        target_phases[i] = ph
        coherence_mat[i] = coh
        sync_order[i] = r_t

    return write_native_file(
        out_path,
        "osc",
        metadata={
            "description": "Multi-Band Coupled Oscillator & Phase-Locking Dynamics Dataset on T^384 (3 Octaves + 16x16 CTC Matrix)",
            "num_samples": N,
            "n_oscillators": n_osc,
            "bands": ["slow_structural(0..127)", "mid_prime_relational(128..255)", "fast_carry_logic_mcq(256..383)"],
            "max_len": max_len,
        },
        arrays={
            "seq_ids": seq_ids,
            "prompt_lens": prompt_lens,
            "seq_lens": seq_lens,
            "target_phases": target_phases,
            "coherence_mat": coherence_mat,
            "sync_order": sync_order,
        },
    )


def compile_all_native_datasets(
    out_dir: Path,
    checkpoint_path: Optional[Path] = None,
    api_base: str = "http://127.0.0.1:4100",
) -> Dict[str, Dict]:
    """Compile ALL 6 native binary datasets (.ls, .mf, .ebr, .geom, .topos, .osc) using the exact model tokenizer."""
    from aime_gpqa_suite import generate_aime_gpqa_train_corpus, get_frozen_aime_gpqa_prompts
    from raven_topos_gen import generate_raven_topos_train_corpus, get_frozen_raven_prompts

    t0 = time.perf_counter()
    cur = build_full_curriculum(seed=42, api_base=api_base)
    eval_prompts = (
        {it["prompt"] for items in cur["eval_unseen"].values() for it in items}
        | get_frozen_aime_gpqa_prompts()
        | get_frozen_raven_prompts()
    )

    # Build expanded test-disjoint pool spanning Core Math + AIME-2026 + GPQA-Diamond + Raven/Topos!
    pool = list(cur["train"])
    seen_p = {it["prompt"] for it in pool}
    for s_idx in range(1, 4):
        ex = build_full_curriculum(seed=1000 * s_idx + 42, api_base=api_base)
        for it in ex["train"]:
            if it["prompt"] not in eval_prompts and (it["tier"] == "epochal_14" or it["prompt"] not in seen_p):
                pool.append(it)
                seen_p.add(it["prompt"])
    pool.extend(generate_pretraining_expansion(seed=7777, exclude_prompts=eval_prompts, n_items=18000))
    pool.extend(generate_aime_gpqa_train_corpus(round_idx=99, n_aime=10000, n_gpqa=10000, exclude_prompts=eval_prompts))
    pool.extend(generate_raven_topos_train_corpus(round_idx=99, n_items=8000, exclude_prompts=eval_prompts))
    random.Random(2026).shuffle(pool)

    # Load exact tokenizer from trained checkpoint so token IDs match 100%!
    if checkpoint_path and checkpoint_path.exists():
        ck = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        tokenizer = MathDigitTokenizer(vocab=ck["vocab"])
    else:
        tokenizer = MathDigitTokenizer(texts=[x["fullText"] for x in pool[:10000]], max_vocab=2048)

    out_dir.mkdir(parents=True, exist_ok=True)
    h_ls = compile_ls_dataset(pool, tokenizer, out_dir / "math_latent.ls", limit=20000)
    h_mf = compile_mf_dataset(tokenizer, out_dir / "math_manifold.mf", exclude_prompts=eval_prompts, n_orbits=6000)
    h_ebr = compile_ebr_dataset(pool, tokenizer, out_dir / "math_resonance.ebr", n_samples=8000)
    h_geom = compile_geom_dataset(pool, tokenizer, out_dir / "math_infogeom.geom", n_samples=12000)
    h_topos = compile_topos_dataset(tokenizer, out_dir / "math_topos.topos", exclude_prompts=eval_prompts, n_triples=6000)
    h_osc = compile_osc_dataset(pool, tokenizer, out_dir / "math_oscillator.osc", n_samples=12000, n_osc=384)

    elapsed = round(time.perf_counter() - t0, 2)
    summary = {"ls": h_ls, "mf": h_mf, "ebr": h_ebr, "geom": h_geom, "topos": h_topos, "osc": h_osc, "elapsed_sec": elapsed}
    print(f"Compiled 6 Native Geometric/Topos/Oscillator Datasets into {out_dir} in {elapsed}s:")
    for key, fname in [
        ("ls", "math_latent.ls"),
        ("mf", "math_manifold.mf"),
        ("ebr", "math_resonance.ebr"),
        ("geom", "math_infogeom.geom"),
        ("topos", "math_topos.topos"),
        ("osc", "math_oscillator.osc"),
    ]:
        h = summary[key]
        kb = h["compressed_bytes"] / 1024.0
        print(f"  {fname:22s} | {h['format']:6s} | {kb:7.1f} KB (zlib) | sha256={h['sha256'][:12]}... | {h['description'][:62]}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="MathFactory Native Geometric Dataset Compiler (.ls, .mf, .ebr, .geom)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    c_p = sub.add_parser("compile", help="Compile all 4 native binary datasets")
    c_p.add_argument("--out-dir", default="E:/epochal-math/data/native-math")
    c_p.add_argument("--checkpoint", default="E:/epochal-math/data/cuda-runs/mathfactory-25m-epochal/checkpoint/epochal_cuda_lora.pt")
    c_p.add_argument("--api", default="http://127.0.0.1:4100")

    i_p = sub.add_parser("inspect", help="Inspect and verify checksum of a .ls/.mf/.ebr/.geom file")
    i_p.add_argument("path")

    args = parser.parse_args()
    if args.cmd == "compile":
        compile_all_native_datasets(Path(args.out_dir), Path(args.checkpoint), api_base=args.api)
    elif args.cmd == "inspect":
        header, arrays = read_native_file(Path(args.path), verify_hash=True)
        print(json.dumps(header, indent=2))
        print(f"Verified SHA-256 & loaded {len(arrays)} tensors cleanly.")


if __name__ == "__main__":
    main()
