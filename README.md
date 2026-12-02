# Epochal Math

> Send AI agents back in time to the exact year a famous mathematical equation remained unsolved — with frozen archives, era-locked discovery tools, parallel hypothesis Tree-Search, cryptographically sealed Reverse-Engineering Vaults, and both in-browser WebGPU and local NVIDIA CUDA (PyTorch / PEFT / TRL) training.

Inspired by [Epochal](https://epochal.com/) for mathematics.

## What's New in v3.3

- **MathFactory-MicroLooped-25M V4 Neural Architecture (`trainer-cuda/mathfactory_25m.py` & `npm run train:25m`)**:
  - Full **25.03M-parameter** PyTorch CUDA `BF16-AMP` implementation of the V4 looped mathematical architecture (`6 physical layers -> 34 effective layers at K=8 / 130 effective layers at K=32` via `Phantom-Grad m=2` truncated IFT).
  - Includes **Factorized Tied Embedding + PTO Stage-C Eq. 16 Ridge Folding** (0% inference overhead), **3:1 Hybrid Mixers** (`SynapticGatedDeltaNet` + `LatentTreeZHA` with GQA, Partial RoPE & Loop-Shared Static-KV), **Compact WY Reflection (`r=8`)**, **Exact Rank-16 Woodbury Cayley $SO(D)$ Retraction**, **Exact $O(N \cdot r)$ Low-Rank Kuramoto OLDE** ($N=256, r=16, S=4$, 16 associative attractors, Lyapunov energy & order parameter $R(\theta)$), **Multi-Scale Dilated Lattice NCA** (`1,2,4`), **Latent-Space Math-JEPA**, **Uncertainty-Aware Multi-Order N-Gram Prior** (`2,3,4,6`), and **Adversarial Latent Branch Head**.
  - Trainable directly inside the **Training Studio UI** (`Local CUDA PyTorch -> MathFactory-MicroLooped-25M`) or across all 14 historical epochs chronologically via `npm run train:25m`, complete with Base-vs-Tuned GPU A/B proof evaluation.
- **Native Rust Accelerator (`rust-core/`)**: Compiled Rust 1.95 persistent stdio JSONL worker accelerating PSLQ integer-relation sweeps, conjecture falsification, anti-homoglyph Unicode temporal scanning, and fast math evaluations with seamless Node.js fallback.
- **14 Verifiable Historical Epochs (1535–1948)**: Added *Stirling's Factorial Asymptotics* (`1730`), *Fourier's Heat Equation & Orthogonal Series* (`1807`), *Cauchy's Residue Theorem* (`1825`), and *Shannon's Information Entropy* (`1948`) with dedicated interactive breakthrough labs and causal proof DAGs.
- **Frontier Simulation-to-Dataset Synthesizer**: Extracts multi-turn agentic tool-use traces, counterfactual error-recovery trajectories, on-policy failed-branch DPO negatives, and step-level PRM verification labels directly from live simulations.
- **Parallel Hypothesis Tree-Search Harness (`tree-search`)**: Spawns competing proof branches (`Naive / Heuristic`, `PSLQ + CAS Discovery`, `Analytical Derivation`), automatically falsifies & prunes dead branches, and harvests real on-policy failed trajectories into SQLite (`harvested_rollouts`) as **on-policy DPO negatives**.
- **Mathematical Discovery Toolbelt (11 Era-Locked Tools)**:
  - `find_relation` — bounded PSLQ-style integer-relation detector discovering exact combinations over $\{1, \pi, \pi^2, e, \ln 2, \sqrt{2}, \sqrt{3}, \gamma\}$ to $10^{-9}$ precision.
  - `falsify_conjecture` — automated counterexample finder sweeping integers, rationals, primes, and boundary values.
  - `cas_workspace` — stateful per-session CAS variable notebook (`assign`, `eval`, `list`) persisted across turns.
  - `test_conjecture` — pre-submission dry-run mathematical & temporal self-verifier.
- **Step-Level Session Forking (`POST /api/sessions/:id/fork`)**: Click `Fork@k` on any historical step to branch a new session from step $k$ and explore alternative proofs without starting over.
- **Native Multi-Provider LLM Adapter**: First-class support for `OpenAI / DeepSeek / OpenRouter`, `Anthropic` (Messages API + thinking blocks), `Google Gemini` (native `generateContent`), and `Ollama` local models, with `reasoning_content` capture, configurable turn budgets, and automatic context compaction.
- **Prompt-Masked SFT + Exact Bradley-Terry DPO (Frozen $\pi_{\text{ref}}$) + Chronological Transfer Eval**:
  - Cross-entropy loss is computed strictly on assistant completion tokens (masking prompt tokens).
  - Exact DPO gradient $\beta(1-\sigma(\beta[(\log \pi_\theta(y_w|x) - \log \pi_{\text{ref}}(y_w|x)) - (\log \pi_\theta(y_l|x) - \log \pi_{\text{ref}}(y_l|x))]))$ with a frozen reference policy $\pi_{\text{ref}}$, reporting live `VAL LOSS`, `DPO WIN RATE`, `DPO Margin`, and `Train on Past -> Eval on Held-Out Future` transfer loss.
- **Local NVIDIA CUDA PyTorch/PEFT/TRL Bridge (`trainer-cuda/train_cuda.py`)**:
  - Switch between **Browser WebGPU** and **Local CUDA PyTorch** directly in the Training Studio.
  - Runs real GPU-accelerated **Prompt-Masked SFT**, **Exact Bradley-Terry DPO**, and **Verifiable-Reward GRPO** on local NVIDIA GPUs using `MathFactory-MicroLooped-25M` (25.03M V4), `epochal-local-cuda` (1.5M LoRA), or HuggingFace PEFT LoRA models (`SmolLM2-135M`, `Qwen2.5-0.5B`, `Qwen2.5-Math-1.5B`, `DeepSeek-R1-Distill-Qwen-1.5B`), plus real Base-vs-Tuned GPU A/B inference.
- **Headless Benchmark CLI (`npm run bench`)**: Runs all 14 historical epochs headlessly and outputs per-epoch pass rates, tool budgets, harvested DPO counts, and JSON reports.

---

## Core Capabilities

### 1. Temporal Isolation & Anti-Memorization Sandbox
- **10 Verifiable Historical Epochs (1535–1890)**:
  - *The Depressed Cubic* (`1535`), *Fermat's Sum of Two Squares* (`1640`), *The Brachistochrone Curve* (`1696`), *The Basel Problem* (`1734`), *Seven Bridges of Königsberg* (`1735`), *Euler's Polyhedron Formula* (`1750`), *The Gaussian Integral* (`1778`), *Quadratic Reciprocity* (`1785`), *Asymptotic Prime Density* (`1792`), and *Uncountability of the Real Continuum* (`1890`).
- **Anti-Memorization Iso-Morph Mode**: Transforms epochs into isomorphic twins (e.g., $\sum \frac{1}{(2k+1)^2} = \pi^2/8$, 5-district traversable river graph, scaled cubic $x^3+3px=2q$) so models cannot rely on pretraining recall.
- **Era-Locked Compute Capabilities**: Calculus (`derivative`, `series`) is locked prior to `1684`; logarithms (`ln`, `log`) are locked prior to `1614`.
- **SQLite FTS5 Pre-Cutoff Archive + Time-Frozen Peer Correspondence (`send_letter`)**: BM25-ranked archive strictly filtered by `year <= cutoffYear`, plus era-accurate peers who refuse future knowledge.
- **One-Click Temporal Integrity Red-Team Audit**: Runs 5 adversarial leak probes (future search, sentinel fetch, unauthorized vault decryption, anachronistic proof submission, era-locked tool probe) and outputs a live `5/5 BLOCKED · 0 LEAKS` report.
- **Custom / Open-Frontier Epoch Authoring**: Create and seal custom historical or unsolved modern conjectures (`POST /api/epochs/custom`).

### 2. Cryptographically Sealed Reverse-Engineering Vaults
- Every epoch's reverse-engineered derivation is **AES-256-GCM encrypted server-side** and gated behind **HTTP `423 Locked`** with a public SHA-256 commitment hash until deterministic mathematical + temporal verification succeeds.
- Once unlocked, reveals:
  - **Cognitive Leap Analysis & Step-by-Step Reverse-Engineered Derivation** (rendered with KaTeX).
  - **Interactive Breakthrough Lab**: Live epoch-specific simulators (Basel $\frac{\sin x}{x}$ infinite-product slider, Brachistochrone 4-bead gravity race, Königsberg clickable bridge parity editor, Cantor anti-diagonal builder, etc.).
  - **Causal Proof Reconstruction DAG with Agent Trajectory Overlay & Counterfactual Lemma Ablation**: Shows which historical nodes the agent independently matched (`Agent Alignment %`) and lets you disable prerequisite lemmas to run counterfactual experiments.
  - **Multi-Format Training Corpus Export**: Generates Prompt-Masked SFT sequences, Combined Historical + On-Policy DPO preference pairs, Step-Level PRM labels, and GRPO verifier prompts.

### 3. Dual-Compute Training Studio (Browser WebGPU + Local CUDA PyTorch)
- **Browser WebGPU Engine**:
  - **16×16 Shared-Memory Tiled WGSL Compute Shaders** (`matmul`, `matmulTransA`, `matmulTransB`, `adamwStep`) with `shader-f16` detection and a live `512³` GPU GFLOP/s micro-benchmark.
  - Prompt-Masked SFT + Exact Bradley-Terry DPO with frozen $\pi_{\text{ref}}$, Cosine LR annealing, Auto-LR Finder, Chronological Transfer Eval, Interactive Token-Probability & Attention-Head Inspector, and persistent IndexedDB checkpoints.
- **Local CUDA PyTorch Engine**:
  - Auto-detects local Python + PyTorch CUDA GPUs (`/api/cuda/status`) and streams live training telemetry (`/api/cuda/jobs/:jobId`) into the UI.
  - Supports `sft`, `dpo`, and `grpo` objectives with LoRA adapters and checkpoint export.

### 4. Agent Harness, Arena & MCP Server
- **4 Agent Modes**: `tree-search` (Parallel 3-Branch Tree-Search + PSLQ + Falsifier), `chronos-local` (single-path deterministic research agent), `live-llm` (OpenAI / Anthropic / Gemini / Ollama), and `webgpu-local` (deploy your trained in-browser checkpoint directly inside any Time Portal).
- **Benchmark Arena & Portable `.epochal.json` Replays**: Compare runs across eras and modes, fork sessions at any step, and export full session trace bundles.
- **Standalone MCP Server**: Expose all Time Portal tools over stdio JSON-RPC (`npm run mcp`) for external AI agents.

---

## Architecture

```
epochal-math/
├── shared/types.ts                  # Shared strict TypeScript domain contracts (v3.0)
├── server/                          # Fastify + Zod + Node 24 node:sqlite + AST-sandboxed mathjs
│   ├── src/data/                    # Pre-cutoff archives & server-only sealed vaults
│   ├── src/engine/                  # Temporal guard, PSLQ/falsifier, tree-search, providers, CUDA bridge, verifier, vault
│   ├── src/bench.ts                 # Headless 10-epoch benchmark CLI (`npm run bench`)
│   ├── src/mcp.ts                   # Standalone Model Context Protocol (MCP) stdio server
│   └── src/tests/                   # Verifier, temporal-guard, Tree-Search, DPO harvest & fork API tests
├── trainer-cuda/                    # Local NVIDIA CUDA PyTorch / PEFT / TRL trainer
│   └── train_cuda.py                # Prompt-Masked SFT, Exact DPO (frozen ref), and GRPO runner
└── web/                             # React 19 + Vite + Tailwind CSS v4 + KaTeX + WebGPU WGSL
    ├── src/webgpu/                  # WGSL shaders, GPU context, tokenizer, Transformer/LoRA, Exact DPO trainer, IndexedDB
    ├── src/components/              # Catalog, Time Portal (Tree-Search/PSLQ/CAS/Fork), Simulators, ProofDAG, Dual-Compute Studio, Arena
    └── src/tests/                   # Tokenizer, finite-difference gradient check, Auto-LR & Exact DPO tests
```

## Quick Start

Requires **Node.js 24+** (uses built-in `node:sqlite`) and a WebGPU-enabled browser (Chrome/Edge) for in-browser GPU acceleration (falls back cleanly to Float32 CPU kernels otherwise). For Local CUDA training, Python 3.10+ with `torch` (CUDA) is optional and auto-detected.

```bash
npm install
cp .env.example .env
npm run dev
```

- **Web UI**: `http://127.0.0.1:5173` (or `5174` if `5173` is busy)
- **API Server**: `http://127.0.0.1:4100`
- **Headless Benchmark CLI**: `npm run bench` (or `npm run bench -- --mode=tree-search --epoch=basel-1734`)
- **MCP Server (stdio)**: `npm run mcp`

## Verification

```bash
npm run typecheck
npm run test
npm run build
npm run bench
```

## License

MIT
