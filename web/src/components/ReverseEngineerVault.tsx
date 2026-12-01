import { Cpu, LockKey, LockKeyOpen, ShieldCheck, Warning } from '@phosphor-icons/react';
import { motion } from 'motion/react';
import type {
  EpochPublic,
  LemmaNote,
  LockedVaultResponse,
  ProofDagNode,
  ReverseEngineerDossier,
  ToolCallEvent,
} from '@shared/types';
import { MathFormula } from '../lib/katex';
import { BreakthroughSimulator } from './BreakthroughSimulator';
import { ProofDAG } from './ProofDAG';

interface ReverseEngineerVaultProps {
  epoch: EpochPublic;
  unlocked: boolean;
  lockedInfo: LockedVaultResponse | null;
  dossier: ReverseEngineerDossier | null;
  loading: boolean;
  lemmas?: LemmaNote[];
  toolCalls?: ToolCallEvent[];
  onCounterfactualAblate?: (node: ProofDagNode) => void;
  onGoToTrainer: () => void;
  onBackToPortal: () => void;
}

export function ReverseEngineerVault({
  epoch,
  unlocked,
  lockedInfo,
  dossier,
  loading,
  lemmas = [],
  toolCalls = [],
  onCounterfactualAblate,
  onGoToTrainer,
  onBackToPortal,
}: ReverseEngineerVaultProps) {
  if (loading) {
    return (
      <div className="rounded-md border border-line bg-surface p-8">
        <div className="h-6 w-48 animate-pulse rounded bg-surface-subtle" />
        <div className="mt-4 h-32 animate-pulse rounded bg-surface-subtle" />
      </div>
    );
  }

  if (!unlocked || !dossier) {
    const commitment = lockedInfo?.commitment ?? epoch.vaultCommitment;
    return (
      <section className="mx-auto max-w-3xl rounded-md border border-line bg-surface p-8">
        <div className="flex items-start gap-4">
          <div className="flex h-12 w-12 shrink-0 items-center justify-center rounded-md border border-amber/30 bg-amber/10 text-amber">
            <LockKey size={24} weight="bold" />
          </div>
          <div className="min-w-0 flex-1">
            <div className="flex flex-wrap items-center gap-2">
              <span className="rounded bg-amber/10 px-2.5 py-0.5 font-mono text-xs font-medium text-amber">
                HTTP 423 · CRYPTOGRAPHICALLY SEALED
              </span>
              <span className="font-mono text-xs text-muted">AES-256-GCM SERVER-SIDE LOCK</span>
            </div>
            <h2 className="mt-2.5 text-2xl font-medium tracking-tight text-ink">
              Reverse-Engineering Vault Locked
            </h2>
            <p className="mt-2 text-sm leading-relaxed text-ink-soft">
              {lockedInfo?.message ??
                'Zero derivation steps, causal graphs, or training sequences are sent to the browser until this session passes deterministic pre-cutoff mathematical verification.'}
            </p>

            <div className="mt-6 rounded-md border border-line bg-bg p-4">
              <div className="font-mono text-xs uppercase tracking-wider text-muted">
                SHA-256 Sealed Commitment
              </div>
              <div className="mt-1.5 break-all font-mono text-xs text-ink">
                {commitment.sha256}
              </div>

              <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-4">
                <div className="rounded border border-line bg-surface px-3 py-2">
                  <div className="font-mono text-[11px] text-muted">STEPS</div>
                  <div className="font-mono text-lg font-medium text-ink tabular-nums">
                    {commitment.stepCount}
                  </div>
                </div>
                <div className="rounded border border-line bg-surface px-3 py-2">
                  <div className="font-mono text-[11px] text-muted">DAG NODES</div>
                  <div className="font-mono text-lg font-medium text-ink tabular-nums">
                    {commitment.lemmaCount}
                  </div>
                </div>
                <div className="rounded border border-line bg-surface px-3 py-2">
                  <div className="font-mono text-[11px] text-muted">DEAD ENDS</div>
                  <div className="font-mono text-lg font-medium text-ink tabular-nums">
                    {commitment.deadEndCount}
                  </div>
                </div>
                <div className="rounded border border-line bg-surface px-3 py-2">
                  <div className="font-mono text-[11px] text-muted">SFT TOKENS</div>
                  <div className="font-mono text-lg font-medium text-ink tabular-nums">
                    ~{commitment.trainingTokenEstimate}
                  </div>
                </div>
              </div>
            </div>

            <div className="mt-6 flex flex-wrap items-center gap-3">
              <button
                type="button"
                onClick={onBackToPortal}
                className="flex h-10 items-center gap-2 rounded-md bg-accent px-4 text-sm font-medium text-white transition-colors hover:bg-accent-hover"
              >
                <span>Return to Time Portal &amp; Solve</span>
              </button>
              <span className="font-mono text-xs text-muted">
                {epoch.verifierHint}
              </span>
            </div>
          </div>
        </div>
      </section>
    );
  }

  return (
    <motion.div
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.4, ease: [0.16, 1, 0.3, 1] }}
      className="space-y-6"
    >
      {/* Unlocked Banner */}
      <section className="rounded-md border border-verified/30 bg-surface p-6">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="max-w-3xl">
            <div className="flex flex-wrap items-center gap-2">
              <span className="inline-flex items-center gap-1.5 rounded bg-verified/10 px-2.5 py-0.5 font-mono text-xs font-medium text-verified">
                <LockKeyOpen size={13} />
                VAULT UNLOCKED · DECRYPTED
              </span>
              <span className="font-mono text-xs text-muted">
                Solved {dossier.solvedYear} · {dossier.solverName}
              </span>
            </div>
            <h2 className="mt-3 text-2xl font-medium tracking-tight text-ink">
              Reverse-Engineered Breakthrough
            </h2>
            <p className="mt-2 text-sm leading-relaxed text-ink-soft">
              {dossier.breakthroughSummary}
            </p>
          </div>

          <button
            type="button"
            onClick={onGoToTrainer}
            className="flex h-11 shrink-0 items-center gap-2 rounded-md bg-accent px-5 text-sm font-medium text-white transition-colors hover:bg-accent-hover active:translate-y-[1px]"
          >
            <Cpu size={16} />
            <span>Train WebGPU Model on Dossier</span>
          </button>
        </div>

        <div className="mt-5 overflow-x-auto rounded-md border border-line bg-bg px-4 py-4">
          <MathFormula latex={dossier.keyInsightLatex} displayMode className="text-base text-ink" />
        </div>

        <div className="mt-4 rounded-md border border-accent/20 bg-accent/5 p-4">
          <div className="font-mono text-xs font-medium uppercase tracking-wider text-accent">
            Cognitive Leap Analysis
          </div>
          <p className="mt-1 text-sm leading-relaxed text-ink">{dossier.cognitiveLeap}</p>
        </div>
      </section>

      {/* Interactive Breakthrough Micro-Simulator */}
      <BreakthroughSimulator epochId={epoch.id} />

      {/* Causal Proof DAG with Agent Overlay & Counterfactual Ablation */}
      <ProofDAG
        nodes={dossier.dagNodes}
        edges={dossier.dagEdges}
        lemmas={lemmas}
        toolCalls={toolCalls}
        onCounterfactualAblate={onCounterfactualAblate}
      />

      {/* Step-by-Step Reverse Engineering */}
      <section className="rounded-md border border-line bg-surface p-6">
        <h3 className="text-lg font-medium text-ink">Step-by-Step Derivation &amp; Cognitive Moves</h3>
        <div className="mt-4 space-y-4">
          {dossier.derivationSteps.map((step) => (
            <article
              key={step.stepNumber}
              className="rounded-md border border-line bg-bg/50 p-4"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2.5">
                  <span className="flex h-6 w-6 items-center justify-center rounded bg-accent font-mono text-xs font-medium text-white">
                    {step.stepNumber}
                  </span>
                  <h4 className="text-sm font-medium text-ink">{step.title}</h4>
                </div>
                <span className="rounded border border-line bg-surface px-2.5 py-0.5 font-mono text-[11px] text-accent">
                  {step.cognitiveMove}
                </span>
              </div>

              <p className="mt-2.5 text-sm leading-relaxed text-ink-soft">{step.intuition}</p>

              <div className="mt-3 overflow-x-auto rounded border border-line bg-surface px-3.5 py-2.5">
                <MathFormula latex={step.mathLatex} displayMode className="text-sm text-ink" />
              </div>

              <div className="mt-2.5 flex items-center gap-2 font-mono text-xs text-verified">
                <ShieldCheck size={14} />
                <span>{step.formalCheck}</span>
              </div>
            </article>
          ))}
        </div>
      </section>

      {/* Historical Dead Ends & Rigor Comparison */}
      <section className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="rounded-md border border-line bg-surface p-6 lg:col-span-7">
          <div className="flex items-center gap-2">
            <Warning size={16} className="text-danger" />
            <h3 className="text-base font-medium text-ink">Historical Dead Ends (Why Others Stalled)</h3>
          </div>
          <div className="mt-4 space-y-3">
            {dossier.deadEnds.map((de) => (
              <div key={de.id} className="rounded-md border border-line bg-bg/60 p-3.5">
                <div className="flex items-center justify-between font-mono text-xs">
                  <span className="font-medium text-ink">{de.mathematician}</span>
                  <span className="text-muted">{de.year}</span>
                </div>
                <div className="mt-1 text-sm font-medium text-ink-soft">{de.approach}</div>
                <p className="mt-1 text-xs leading-relaxed text-muted">{de.whyItStalled}</p>
              </div>
            ))}
          </div>
        </div>

        <div className="rounded-md border border-line bg-surface p-6 lg:col-span-5">
          <h3 className="text-base font-medium text-ink">Historical Heuristic vs. Modern Rigor</h3>
          <p className="mt-3 text-sm leading-relaxed text-ink-soft">
            {dossier.historicalVsModernNote}
          </p>
          <div className="mt-4 border-t border-line pt-4">
            <div className="font-mono text-xs uppercase tracking-wider text-muted">
              Verification Summary
            </div>
            <p className="mt-1 font-mono text-xs text-verified">{dossier.verificationSummary}</p>
          </div>
        </div>
      </section>
    </motion.div>
  );
}
