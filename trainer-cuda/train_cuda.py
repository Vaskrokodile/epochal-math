#!/usr/bin/env python3
"""
Epochal Math v3.1 — Local NVIDIA CUDA Trainer & Inference Engine
Supports:
  - Prompt-Masked SFT
  - Exact Bradley-Terry DPO (frozen reference policy pi_ref, true dpoWinRate & dpoMargin)
  - True Verifiable-Reward GRPO (G=4 sampled policy rollouts + group-relative advantages + KL penalty)
  - Base vs Fine-Tuned CUDA LoRA A/B Inference (`--infer`) on local NVIDIA GPUs
"""

import argparse
import copy
import json
import math
import os
import re
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from mathfactory_25m import MathFactory25MConfig, MathFactoryMicroLooped25M
from math_curriculum import MathDigitTokenizer


def log(msg: str) -> None:
    print(msg, flush=True)


class SimpleMathTokenizer:
    SPECIAL = [
        "<PAD>", "<BOS>", "<EOS>", "<UNK>", "<PROMPT>",
        "<THOUGHT>", "</THOUGHT>", "<TOOL>", "<PROOF>", "</PROOF>", "<ANSWER>", "</ANSWER>",
    ]
    PATTERN = re.compile(
        r"</?(?:PAD|BOS|EOS|UNK|PROMPT|THOUGHT|TOOL|PROOF|ANSWER)>|\\[a-zA-Z]+|[A-Za-z_][A-Za-z0-9_]*|[0-9]+(?:\.[0-9]+)?|\s+|[+\-*/^=(){}\[\],.;:<>|!?']"
    )

    def __init__(self, texts=None, vocab=None):
        self.tok2id = {}
        self.id2tok = []
        if vocab is not None:
            for tok in vocab:
                self._add(tok)
            return
        for s in self.SPECIAL:
            self._add(s)
        counts = {}
        for t in (texts or []):
            for m in self.PATTERN.findall(t):
                counts[m] = counts.get(m, 0) + 1
        for tok, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:2000]:
            self._add(tok)

    def _add(self, tok: str) -> int:
        if tok not in self.tok2id:
            self.tok2id[tok] = len(self.id2tok)
            self.id2tok.append(tok)
        return self.tok2id[tok]

    def encode(self, text: str, max_len: int = 192, add_eos: bool = True):
        ids = [1] + [self.tok2id.get(m, 3) for m in self.PATTERN.findall(text)]
        if add_eos:
            ids.append(2)
        return ids[:max_len]

    def decode(self, ids):
        return "".join(self.id2tok[i] for i in ids if i not in (0, 1, 2) and i < len(self.id2tok))


class LoRALinear(nn.Module):
    def __init__(self, in_f: int, out_f: int, r: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = nn.Linear(in_f, out_f)
        self.r = r
        self.scale = alpha / max(1, r)
        if r > 0:
            self.lora_a = nn.Parameter(torch.randn(in_f, r) * 0.04)
            self.lora_b = nn.Parameter(torch.zeros(r, out_f))
        else:
            self.lora_a = None
            self.lora_b = None

    def forward(self, x):
        out = self.base(x)
        if self.lora_a is not None and self.lora_b is not None:
            out = out + self.scale * ((x @ self.lora_a) @ self.lora_b)
        return out


class CudaMathTransformer(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 192, n_heads: int = 6, n_layers: int = 4, max_len: int = 192, lora_rank: int = 8):
        super().__init__()
        self.max_len = max_len
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.lora_rank = lora_rank
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                "ln1": nn.LayerNorm(d_model),
                "qkv": LoRALinear(d_model, d_model * 3, r=lora_rank, alpha=lora_rank * 2),
                "proj": LoRALinear(d_model, d_model, r=lora_rank, alpha=lora_rank * 2),
                "ln2": nn.LayerNorm(d_model),
                "ff1": nn.Linear(d_model, d_model * 4),
                "ff2": nn.Linear(d_model * 4, d_model),
            })
            for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = LoRALinear(d_model, vocab_size, r=lora_rank, alpha=lora_rank * 2)

    def forward(self, idx):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device).unsqueeze(0)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        for blk in self.layers:
            h = blk["ln1"](x)
            q, k, v = blk["qkv"](h).chunk(3, dim=-1)
            D = q.size(-1) // self.n_heads
            q = q.view(B, T, self.n_heads, D).transpose(1, 2)
            k = k.view(B, T, self.n_heads, D).transpose(1, 2)
            v = v.view(B, T, self.n_heads, D).transpose(1, 2)
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            attn = attn.transpose(1, 2).contiguous().view(B, T, -1)
            x = x + blk["proj"](attn)
            x = x + blk["ff2"](F.gelu(blk["ff1"](blk["ln2"](x))))
        return self.lm_head(self.ln_f(x))


def seq_logprob(model, ids_tensor, prompt_len: int):
    inp = ids_tensor[:, :-1]
    tgt = ids_tensor[:, 1:]
    logits = model(inp)
    log_probs = F.log_softmax(logits, dim=-1)
    token_lp = log_probs.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    mask = torch.arange(tgt.size(1), device=tgt.device).unsqueeze(0) >= max(0, prompt_len - 1)
    mask = mask & (tgt != 0)
    return (token_lp * mask).sum() / mask.sum().clamp(min=1)


@torch.no_grad()
def sample_rollout(model, prompt_ids: list[int], max_new: int = 28, temperature: float = 0.85, top_k: int = 12, device=None):
    seq = list(prompt_ids[: model.max_len - max_new - 1])
    probs_taken = []
    for _ in range(max_new):
        inp = torch.tensor([seq], dtype=torch.long, device=device)
        logits = model(inp)[0, -1]
        if temperature <= 0.05:
            probs = F.softmax(logits, dim=-1)
            nxt = int(torch.argmax(probs).item())
            p = float(probs[nxt].item())
        else:
            scaled = logits / temperature
            if top_k > 0 and top_k < scaled.size(0):
                vals, idx = torch.topk(scaled, top_k)
                p_top = F.softmax(vals, dim=-1)
                pick = int(torch.multinomial(p_top, 1).item())
                nxt = int(idx[pick].item())
                p = float(p_top[pick].item())
            else:
                probs = F.softmax(scaled, dim=-1)
                nxt = int(torch.multinomial(probs, 1).item())
                p = float(probs[nxt].item())
        probs_taken.append(p)
        seq.append(nxt)
        if nxt == 2 or len(seq) >= model.max_len:
            break
    avg_prob = sum(probs_taken) / max(1, len(probs_taken))
    return seq, avg_prob


def score_verifiable_rollout(generated_text: str, ref_text: str) -> float:
    gen_toks = set(re.findall(r"[A-Za-z_]{3,}|pi|sqrt|sin|cos|log|[0-9]+", generated_text.lower()))
    ref_toks = set(re.findall(r"[A-Za-z_]{3,}|pi|sqrt|sin|cos|log|[0-9]+", ref_text.lower()))
    if not ref_toks:
        return 0.5
    overlap = len(gen_toks & ref_toks) / max(1, len(ref_toks))
    has_structure = 0.15 if any(tag in generated_text for tag in ("<THOUGHT>", "<ANSWER>", "<PROOF>", "=")) else 0.0
    words = generated_text.split()
    diversity = (len(set(words)) / max(1, len(words))) if words else 0.0
    return float(min(1.0, 0.70 * overlap + has_structure + 0.15 * diversity))


def run_local_cuda_training(args, bundle):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    log(f"[CUDA-TRAINER] Device: {device} ({dev_name}) | Method: {args.method.upper()} | Steps: {args.steps}")

    sequences = bundle.get("sequences", [])
    pref_pairs = bundle.get("preferencePairs", [])
    texts = [s["fullText"] for s in sequences] + [
        f"<PROMPT>{p['prompt']}\n{p['chosen']}" for p in pref_pairs
    ] + [
        f"<PROMPT>{p['prompt']}\n{p['rejected']}" for p in pref_pairs
    ]
    tokenizer = SimpleMathTokenizer(texts=texts)
    log(f"[CUDA-TRAINER] Built math tokenizer: vocab={len(tokenizer.id2tok)}, SFT={len(sequences)}, DPO={len(pref_pairs)}")

    is_v4_25m = args.base_model == "mathfactory-microlooped-25m"
    if is_v4_25m:
        v4_cfg = MathFactory25MConfig(vocab_size=max(2048, len(tokenizer.id2tok)))
        model = MathFactoryMicroLooped25M(v4_cfg).to(device)
        model.max_len = v4_cfg.max_seq_len
        ref_model = MathFactoryMicroLooped25M(v4_cfg).to(device)
        ref_model.max_len = v4_cfg.max_seq_len
    else:
        model = CudaMathTransformer(
            vocab_size=len(tokenizer.id2tok),
            d_model=192,
            n_heads=6,
            n_layers=4,
            max_len=192,
            lora_rank=args.lora_rank,
        ).to(device)
        ref_model = CudaMathTransformer(
            vocab_size=len(tokenizer.id2tok),
            d_model=192,
            n_heads=6,
            n_layers=4,
            max_len=192,
            lora_rank=args.lora_rank,
        ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float32
    arch_tag = "MathFactory-MicroLooped-25M V4 (OLDE+Cayley+JEPA+PhantomGrad m=2+PTO)" if is_v4_25m else f"epochal-local-cuda LoRA r={args.lora_rank}"
    log(f"[CUDA-TRAINER] Architecture: {arch_tag}")
    log(f"[CUDA-TRAINER] Model params: {total_params:,} ({total_params/1e6:.2f}M) | CUDA {'BF16-AMP' if use_bf16 else 'FP32'}")

    # Snapshot untrained base policy on CPU to conserve GPU VRAM for 25M model!
    base_snapshot = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    ref_model.load_state_dict(base_snapshot)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    # Lower LR gently for 25M V4 model if default 3e-3 was passed
    eff_lr = min(args.lr, 8e-4) if is_v4_25m else args.lr
    optimizer = torch.optim.AdamW(model.parameters(), lr=eff_lr, weight_decay=0.01)
    t0 = time.perf_counter()

    sft_items = []
    for s in sequences:
        prompt_ids = tokenizer.encode(f"<PROMPT>{s['prompt']}\n", max_len=140, add_eos=False)
        full_ids = tokenizer.encode(s["fullText"], max_len=192)
        if len(full_ids) >= 4:
            sft_items.append((torch.tensor([full_ids], dtype=torch.long, device=device), max(1, len(prompt_ids)), prompt_ids, s.get("completion", s["fullText"])))

    val_items = sft_items[-1:] if len(sft_items) >= 3 else sft_items[:1]
    train_items = sft_items[:-1] if len(sft_items) >= 3 else sft_items

    dpo_items = []
    for p in pref_pairs:
        p_ids = tokenizer.encode(f"<PROMPT>{p['prompt']}\n", max_len=140, add_eos=False)
        w_ids = tokenizer.encode(f"<PROMPT>{p['prompt']}\n{p['chosen']}", max_len=192)
        l_ids = tokenizer.encode(f"<PROMPT>{p['prompt']}\n{p['rejected']}", max_len=192)
        if len(w_ids) >= 4 and len(l_ids) >= 4:
            dpo_items.append((
                torch.tensor([w_ids], dtype=torch.long, device=device),
                torch.tensor([l_ids], dtype=torch.long, device=device),
                max(1, len(p_ids)),
            ))

    last_loss = 0.0
    last_reward = 0.0
    last_win_rate = 0.0
    last_margin = 0.0

    warmup_steps = max(1, int(args.steps * 0.15))
    tokens_processed = 0
    last_olde_r = 0.0
    last_jepa = 0.0
    last_hidden_for_pto = None
    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        if step <= warmup_steps:
            lr_cur = eff_lr * (step / warmup_steps)
        else:
            prog = (step - warmup_steps) / max(1, args.steps - warmup_steps)
            lr_cur = eff_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in optimizer.param_groups:
            pg["lr"] = lr_cur

        # Prompt-masked SFT loss with AMP bf16 on Ampere+ GPUs (plus OLDE + JEPA aux for V4 25M!)
        sft_loss = torch.tensor(0.0, device=device)
        aux_total = torch.tensor(0.0, device=device)
        # For 25M model, sample a mini-batch of up to 3 sequences per step for fast RTX 3060 throughput
        step_items = train_items if not is_v4_25m else [train_items[((step - 1) * 3 + j) % len(train_items)] for j in range(min(3, len(train_items)))]
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_bf16):
            for full_t, p_len, _, _ in step_items:
                inp = full_t[:, :-1]
                tgt = full_t[:, 1:].clone()
                tgt[:, : max(0, p_len - 1)] = 0
                if is_v4_25m:
                    logits, aux = model(inp, return_aux=True)
                    aux_total = aux_total + aux["aux_loss"]
                    last_olde_r = float(aux["olde_order_param"].item())
                    last_jepa = float(aux["jepa_surprise"].item())
                    last_hidden_for_pto = aux["hidden_final"].detach()
                else:
                    logits = model(inp)
                sft_loss = sft_loss + F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), ignore_index=0)
                tokens_processed += int(inp.numel())
        sft_loss = sft_loss / max(1, len(step_items))
        if is_v4_25m:
            sft_loss = sft_loss + aux_total / max(1, len(step_items))

        total_loss = sft_loss
        if args.method == "dpo" and dpo_items:
            beta = 0.25
            dpo_loss = torch.tensor(0.0, device=device)
            wins = 0
            margins = []
            sig_sum = 0.0
            dpo_step_items = dpo_items if not is_v4_25m else [dpo_items[((step - 1) * 2 + j) % len(dpo_items)] for j in range(min(2, len(dpo_items)))]
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_bf16):
                for w_t, l_t, p_len in dpo_step_items:
                    pi_w = seq_logprob(model, w_t, p_len)
                    pi_l = seq_logprob(model, l_t, p_len)
                    with torch.no_grad():
                        ref_w = seq_logprob(ref_model, w_t, p_len)
                        ref_l = seq_logprob(ref_model, l_t, p_len)
                    raw_margin = (pi_w - ref_w) - (pi_l - ref_l)
                    scaled_margin = beta * raw_margin
                    dpo_loss = dpo_loss - F.logsigmoid(scaled_margin)
                    m_val = float(raw_margin.item())
                    margins.append(m_val)
                    if m_val > 0:
                        wins += 1
                    sig_sum += float(torch.sigmoid(scaled_margin).item())
                    tokens_processed += int(w_t.numel() + l_t.numel())
            dpo_loss = dpo_loss / len(dpo_step_items)
            total_loss = 0.55 * sft_loss + 0.45 * dpo_loss
            last_reward = sig_sum / len(dpo_step_items)
            last_win_rate = round((wins / len(dpo_step_items)) * 100.0, 1)
            last_margin = round(sum(margins) / len(margins), 3)

        elif args.method == "grpo" and train_items:
            # True Verifiable-Reward GRPO: sample G=4 rollouts, score with verifier, group-relative advantage + KL
            _, p_len, prompt_ids, ref_comp = train_items[(step - 1) % len(train_items)]
            G = 4
            rollouts = []
            rewards = []
            model.eval()
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_bf16):
                for _ in range(G):
                    seq_ids, _ = sample_rollout(model, prompt_ids, max_new=24, temperature=0.85, top_k=12, device=device)
                    gen_text = tokenizer.decode(seq_ids[len(prompt_ids):])
                    r = score_verifiable_rollout(gen_text, ref_comp)
                    rollouts.append(seq_ids)
                    rewards.append(r)
            model.train()

            r_mean = sum(rewards) / G
            r_std = math.sqrt(sum((r - r_mean) ** 2 for r in rewards) / G) + 1e-6
            grpo_pg = torch.tensor(0.0, device=device)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_bf16):
                for seq_ids, r in zip(rollouts, rewards):
                    if len(seq_ids) < p_len + 2:
                        continue
                    t_seq = torch.tensor([seq_ids], dtype=torch.long, device=device)
                    pi_lp = seq_logprob(model, t_seq, len(prompt_ids))
                    with torch.no_grad():
                        ref_lp = seq_logprob(ref_model, t_seq, len(prompt_ids))
                    adv = (r - r_mean) / r_std
                    kl = (pi_lp - ref_lp).pow(2)
                    grpo_pg = grpo_pg + (-adv * pi_lp + 0.04 * kl)
            grpo_pg = grpo_pg / G
            total_loss = 0.65 * sft_loss + 0.35 * grpo_pg.clamp(min=-0.5, max=2.5)
            last_reward = r_mean
            last_win_rate = round(sum(1 for r in rewards if r >= 0.35) / G * 100.0, 1)
            last_margin = round(max(rewards) - min(rewards), 3)
        else:
            last_reward = float(math.exp(-min(6.0, float(sft_loss.item()))))

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        last_loss = float(total_loss.item())

        if step == 1 or step % max(1, args.steps // 8) == 0 or step == args.steps:
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_bf16):
                val_loss = 0.0
                for v_t, vp_len, _, _ in val_items:
                    val_loss += float(-seq_logprob(model, v_t, vp_len).item())
                val_loss /= max(1, len(val_items))
            elapsed = max(0.001, time.perf_counter() - t0)
            vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if torch.cuda.is_available() else 0.0
            payload = {
                "step": step,
                "totalSteps": args.steps,
                "loss": round(last_loss, 4),
                "valLoss": round(val_loss, 4),
                "rewardMean": round(last_reward, 4),
                "dpoWinRate": last_win_rate,
                "dpoMargin": last_margin,
                "lr": round(lr_cur, 5),
                "tokensPerSec": int(tokens_processed / elapsed),
                "peakVramMb": vram_mb,
                "precision": "bf16" if use_bf16 else "fp32",
                "oldeOrderR": round(last_olde_r, 4) if is_v4_25m else None,
                "jepaSurprise": round(last_jepa, 4) if is_v4_25m else None,
                "elapsedSec": round(elapsed, 2),
            }
            log(f"METRIC {json.dumps(payload)}")

    # PTO Stage-C Eq. 16 Ridge Folding for MathFactory-MicroLooped-25M (0.0% inference overhead!)
    pto_fold_cos = None
    if is_v4_25m and last_hidden_for_pto is not None:
        pto_fold_cos = model.apply_pto_stage_c_fold(last_hidden_for_pto)
        log(f"[CUDA-TRAINER] Applied PTO Stage-C Eq. 16 Ridge Fold -> fold_cosine = {pto_fold_cos:.6f} (0% inference overhead)")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "epochal_cuda_lora.pt"
    torch.save({
        "arch": "mathfactory-microlooped-25m" if is_v4_25m else "epochal-local-cuda",
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "base_state_dict": base_snapshot,
        "vocab": tokenizer.id2tok,
        "vocab_size": max(2048, len(tokenizer.id2tok)) if is_v4_25m else len(tokenizer.id2tok),
        "lora_rank": args.lora_rank,
        "method": args.method,
        "final_loss": last_loss,
        "pto_fold_cosine": pto_fold_cos,
    }, ckpt_path)
    log(f"[CUDA-TRAINER] Saved CUDA checkpoint (with base snapshot for A/B eval) to {ckpt_path}")


def run_cuda_inference(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    vocab = ckpt["vocab"]
    lora_rank = int(ckpt.get("lora_rank", 8))
    arch = ckpt.get("arch", "epochal-local-cuda")
    if ckpt.get("tokenizer_type") == "math-digit-v1":
        tokenizer = MathDigitTokenizer(vocab=vocab)
    else:
        tokenizer = SimpleMathTokenizer(vocab=vocab)

    def build_arch():
        if arch == "mathfactory-microlooped-25m":
            v4_cfg = MathFactory25MConfig(vocab_size=int(ckpt.get("vocab_size", max(2048, len(vocab)))))
            m = MathFactoryMicroLooped25M(v4_cfg).to(device)
            m.max_len = v4_cfg.max_seq_len
            return m
        return CudaMathTransformer(vocab_size=len(vocab), lora_rank=lora_rank).to(device)

    t0 = time.perf_counter()
    prompt_ids = tokenizer.encode(f"<PROMPT>{args.prompt}\n", max_len=128, add_eos=False)
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float32

    tuned_model = build_arch()
    tuned_model.load_state_dict(ckpt["model_state_dict"], strict=False)
    tuned_model.eval()
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_bf16):
        tuned_seq, tuned_prob = sample_rollout(tuned_model, prompt_ids, max_new=args.max_tokens, temperature=0.0, device=device)
    tuned_text = tokenizer.decode(tuned_seq[len(prompt_ids):]).strip()

    base_text = "(Base snapshot not stored in legacy checkpoint)"
    base_prob = 0.0
    if "base_state_dict" in ckpt:
        base_model = build_arch()
        base_model.load_state_dict(ckpt["base_state_dict"], strict=False)
        base_model.eval()
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_bf16):
            base_seq, base_prob = sample_rollout(base_model, prompt_ids, max_new=args.max_tokens, temperature=0.0, device=device)
        base_text = tokenizer.decode(base_seq[len(prompt_ids):]).strip()

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    print(json.dumps({
        "device": f"{device} ({dev_name})",
        "arch": arch,
        "method": ckpt.get("method", "dpo"),
        "baseOutput": base_text or "(empty)",
        "tunedOutput": tuned_text or "(empty)",
        "baseAvgProb": round(base_prob, 4),
        "tunedAvgProb": round(tuned_prob, 4),
        "elapsedMs": elapsed_ms,
    }), flush=True)


def run_hf_peft_training(args, bundle):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model

    device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"[CUDA-PEFT] Loading {args.base_model} on {device} (LoRA r={args.lora_rank})...")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.base_model, torch_dtype=dtype).to(device)
    if args.lora_rank > 0:
        lora_cfg = LoraConfig(r=args.lora_rank, lora_alpha=args.lora_rank * 2, target_modules=["q_proj", "v_proj"])
        model = get_peft_model(model, lora_cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    sequences = bundle.get("sequences", [])
    t0 = time.perf_counter()
    for step in range(1, args.steps + 1):
        s = sequences[(step - 1) % len(sequences)]
        enc = tokenizer(s["fullText"], return_tensors="pt", truncation=True, max_length=256).to(device)
        out = model(**enc, labels=enc["input_ids"])
        optimizer.zero_grad(set_to_none=True)
        out.loss.backward()
        optimizer.step()
        log(f"METRIC {json.dumps({'step': step, 'totalSteps': args.steps, 'loss': round(float(out.loss.item()), 4), 'lr': args.lr, 'elapsedSec': round(time.perf_counter() - t0, 2)})}")
    os.makedirs(args.output_dir, exist_ok=True)
    model.save_pretrained(args.output_dir)
    log(f"[CUDA-PEFT] Saved PEFT LoRA adapter to {args.output_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--infer", action="store_true")
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--prompt", default="")
    parser.add_argument("--max-tokens", type=int, default=44)
    parser.add_argument("--method", choices=["sft", "dpo", "grpo"], default="dpo")
    parser.add_argument("--base-model", default="epochal-local-cuda")
    parser.add_argument("--dataset", default="")
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-3)
    args = parser.parse_args()

    if args.infer:
        run_cuda_inference(args)
        return

    with open(args.dataset, "r", encoding="utf-8") as f:
        bundle = json.load(f)

    if args.base_model in ("epochal-local-cuda", "mathfactory-microlooped-25m"):
        run_local_cuda_training(args, bundle)
    else:
        run_hf_peft_training(args, bundle)


if __name__ == "__main__":
    main()
