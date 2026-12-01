# Epochal Math

> Send AI agents back in time to the exact year a famous mathematical equation remained unsolved — with frozen archives, era-locked compute tools, cryptographically sealed Reverse-Engineering Vaults, and an in-browser WebGPU Transformer/LoRA/DPO trainer.

Inspired by [Epochal](https://epochal.com/) for mathematics.

## Key Features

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

### 3. In-Browser WebGPU Transformer, LoRA & DPO Studio
- **16×16 Shared-Memory Tiled WGSL Compute Shaders** (`matmul`, `matmulTransA`, `matmulTransB`, `adamwStep`) with `shader-f16` detection and a live `512³` GPU GFLOP/s micro-benchmark.
- **Multi-Epoch Curriculum + Cosine LR Annealing + Auto-LR Finder + DPO Dead-End Contrastive Loss**: Train directly on unlocked SFT sequences and `(chosen: breakthrough, rejected: historical dead end)` preference pairs, or export `SFT .jsonl`, `DPO .jsonl`, and model checkpoints.
- **Interactive Token-Probability & Attention-Head Inspector**: Click any generated proof token to inspect Top-5 next-token probabilities and context attention heatmaps.
- **Persistent IndexedDB Checkpoints**: Save trained models across reloads and deploy them back inside any Time Portal under `WebGPU-Trained Local Model`.

### 4. Agent Harness, Arena & MCP Server
- **3 Agent Modes**: Built-in `Chronos-Local` symbolic research agent (zero API key required), OpenAI-compatible / local Ollama `live-llm`, and `WebGPU-Trained Local Model`.
- **Benchmark Arena & Portable `.epochal.json` Replays**: Compare runs across eras and modes, and export full session trace bundles.
- **Standalone MCP Server**: Expose all Time Portal tools over stdio JSON-RPC (`npm --workspace=server run mcp`) for external AI agents.

---

## Architecture

```
epochal-math/
├── shared/types.ts                  # Shared strict TypeScript domain contracts
├── server/                          # Fastify + Zod + Node 24 node:sqlite + AST-sandboxed mathjs
│   ├── src/data/                    # Pre-cutoff archives & server-only sealed vaults
│   ├── src/engine/                  # Temporal guard, era locks, verifier, red-team, vault, agent harness
│   ├── src/mcp.ts                   # Standalone Model Context Protocol (MCP) stdio server
│   └── src/tests/                   # Verifier, temporal-guard, and full API lifecycle tests
└── web/                             # React 19 + Vite + Tailwind CSS v4 + KaTeX + WebGPU WGSL
    ├── src/webgpu/                  # WGSL shaders, GPU context, tokenizer, Transformer/LoRA, DPO trainer, IndexedDB
    ├── src/components/              # Catalog, Time Portal, Breakthrough Simulators, ProofDAG, WebGPU Lab, Arena
    └── src/tests/                   # Tokenizer, finite-difference gradient check, Auto-LR & DPO convergence tests
```

## Quick Start

Requires **Node.js 24+** (uses built-in `node:sqlite`) and a WebGPU-enabled browser (Chrome/Edge) for hardware GPU acceleration (falls back cleanly to Float32 CPU kernels otherwise).

```bash
npm install
cp .env.example .env
npm run dev
```

- **Web UI**: `http://127.0.0.1:5173` (or `5174` if `5173` is busy)
- **API Server**: `http://127.0.0.1:4100`
- **MCP Server (stdio)**: `npm --workspace=server run mcp`

## Verification

```bash
npm run typecheck
npm run test
npm run build
```

## License

MIT
