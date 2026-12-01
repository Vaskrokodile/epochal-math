import { ArrowRight, LockKey, LockKeyOpen, MapPin, Plus, Scroll, Shuffle } from '@phosphor-icons/react';
import { motion } from 'motion/react';
import type { EpochPublic, SessionRecord } from '@shared/types';
import { MathFormula } from '../lib/katex';

interface EpochCatalogProps {
  epochs: EpochPublic[];
  sessions: SessionRecord[];
  loading: boolean;
  isomorphMode: boolean;
  onToggleIsomorphMode: (v: boolean) => void;
  onEnterEpoch: (epoch: EpochPublic) => void;
  onResumeSession: (session: SessionRecord) => void;
  onOpenCustomModal: () => void;
}

export function EpochCatalog({
  epochs,
  sessions,
  loading,
  isomorphMode,
  onToggleIsomorphMode,
  onEnterEpoch,
  onResumeSession,
  onOpenCustomModal,
}: EpochCatalogProps) {
  const sorted = [...epochs].sort((a, b) => a.year - b.year);
  const solvedEpochIds = new Set(sessions.filter((s) => s.unlocked).map((s) => s.epochId));
  const minYear = sorted[0]?.year ?? 1535;
  const maxYear = sorted[sorted.length - 1]?.year ?? 1890;

  return (
    <main className="mx-auto max-w-[1440px] px-6 py-10">
      <section className="grid grid-cols-1 gap-8 border-b border-line pb-8 lg:grid-cols-12 lg:items-end">
        <div className="lg:col-span-7">
          <p className="font-mono text-xs uppercase tracking-[0.18em] text-accent">
            Temporal Mathematical Sandbox · v3.0
          </p>
          <h1 className="mt-3 text-4xl font-medium tracking-tight text-ink md:text-5xl">
            Send AI agents back before the theorem existed.
          </h1>
          <p className="mt-3 max-w-[62ch] text-base leading-relaxed text-ink-soft">
            Freeze archives, discovery tools, and peers to the exact cutoff year. Run parallel Tree-Search + PSLQ, unlock sealed derivations only after proof, then train via Browser WebGPU or Local CUDA PyTorch.
          </p>
        </div>

        <div className="space-y-3 lg:col-span-5">
          <div className="grid grid-cols-3 gap-3">
            <div className="rounded-md border border-line bg-surface p-3.5">
              <div className="font-mono text-xs text-muted">EPOCHS</div>
              <div className="mt-1 font-mono text-2xl font-medium text-ink tabular-nums">
                {epochs.length}
              </div>
            </div>
            <div className="rounded-md border border-line bg-surface p-3.5">
              <div className="font-mono text-xs text-muted">UNLOCKED</div>
              <div className="mt-1 font-mono text-2xl font-medium text-verified tabular-nums">
                {solvedEpochIds.size}
              </div>
            </div>
            <div className="rounded-md border border-line bg-surface p-3.5">
              <div className="font-mono text-xs text-muted">SPAN</div>
              <div className="mt-1 font-mono text-2xl font-medium text-ink tabular-nums">
                {Math.max(1, maxYear - minYear)}y
              </div>
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-line bg-surface px-3.5 py-2.5">
            <label className="flex cursor-pointer items-center gap-2 text-xs text-ink">
              <input
                type="checkbox"
                checked={isomorphMode}
                onChange={(e) => onToggleIsomorphMode(e.target.checked)}
                className="accent-accent"
              />
              <Shuffle size={14} className="text-accent" />
              <span className="font-medium">Anti-Memorization Iso-Morph Mode</span>
            </label>
            <button
              type="button"
              onClick={onOpenCustomModal}
              className="flex h-8 items-center gap-1.5 rounded border border-line bg-bg px-2.5 font-mono text-xs font-medium text-ink hover:border-accent"
            >
              <Plus size={13} />
              <span>Custom / Open Frontier</span>
            </button>
          </div>
        </div>
      </section>

      <section className="mt-6 flex flex-wrap items-center gap-2 border-b border-line pb-6">
        <span className="mr-2 font-mono text-xs uppercase tracking-[0.14em] text-muted">
          Chronology
        </span>
        {sorted.map((ep) => {
          const isUnlocked = solvedEpochIds.has(ep.id);
          return (
            <button
              key={ep.id}
              type="button"
              onClick={() => onEnterEpoch(ep)}
              className="flex items-center gap-2 rounded-md border border-line bg-surface px-2.5 py-1.5 font-mono text-xs text-ink-soft transition-colors hover:border-accent hover:text-ink tabular-nums"
            >
              <span className={`h-1.5 w-1.5 rounded-full ${isUnlocked ? 'bg-verified' : 'bg-amber'}`} />
              <span className="font-medium text-ink">{ep.year}</span>
              <span className="hidden sm:inline">{ep.title}</span>
            </button>
          );
        })}
      </section>

      {loading ? (
        <div className="mt-8 grid grid-cols-1 gap-6 md:grid-cols-2 lg:grid-cols-3">
          {[0, 1, 2, 3, 4, 5].map((i) => (
            <div key={i} className="h-72 animate-pulse rounded-md border border-line bg-surface p-6" />
          ))}
        </div>
      ) : (
        <section className="mt-8 grid grid-cols-1 gap-6 md:grid-cols-2 lg:grid-cols-3">
          {sorted.map((epoch, idx) => {
            const isUnlocked = solvedEpochIds.has(epoch.id);
            const existingSession = sessions.find((s) => s.epochId === epoch.id);
            const activeIso = isomorphMode && epoch.isomorph;
            const eqLatex = activeIso ? activeIso.equationLatex : epoch.equationLatex;
            const desc = activeIso ? activeIso.problemStatement : epoch.problemStatement;

            return (
              <motion.article
                key={epoch.id}
                initial={{ opacity: 0, y: 12 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.28, delay: Math.min(idx * 0.03, 0.25), ease: [0.16, 1, 0.3, 1] }}
                className="flex flex-col justify-between rounded-md border border-line bg-surface p-6 transition-colors hover:border-ink/30"
              >
                <div>
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-1.5">
                      <span className="rounded-md border border-line bg-surface-subtle px-2.5 py-1 font-mono text-xs font-medium text-ink tabular-nums">
                        {epoch.cutoffDate}
                      </span>
                      {activeIso && (
                        <span className="rounded bg-accent/10 px-2 py-1 font-mono text-[10px] font-medium text-accent">
                          ISO-TWIN
                        </span>
                      )}
                      {epoch.isOpenFrontier && (
                        <span className="rounded bg-amber/10 px-2 py-1 font-mono text-[10px] font-medium text-amber">
                          OPEN FRONTIER
                        </span>
                      )}
                    </div>
                    <span
                      className={`inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 font-mono text-xs font-medium ${
                        isUnlocked ? 'bg-verified/10 text-verified' : 'bg-amber/10 text-amber'
                      }`}
                    >
                      {isUnlocked ? <LockKeyOpen size={13} /> : <LockKey size={13} />}
                      {isUnlocked ? 'UNLOCKED' : 'SEALED'}
                    </span>
                  </div>

                  <h2 className="mt-4 text-lg font-medium tracking-tight text-ink">
                    {activeIso ? activeIso.title : epoch.title}
                  </h2>

                  <div className="mt-1.5 flex items-center gap-3 text-xs text-muted">
                    <span className="inline-flex items-center gap-1">
                      <MapPin size={13} />
                      {epoch.location}
                    </span>
                    <span className="font-mono">{epoch.difficulty}</span>
                  </div>

                  <div className="mt-4 overflow-x-auto rounded-md border border-line bg-bg px-3.5 py-3">
                    <MathFormula latex={eqLatex} displayMode className="text-sm text-ink" />
                  </div>

                  <p className="mt-4 line-clamp-3 text-sm leading-relaxed text-ink-soft">{desc}</p>
                </div>

                <div className="mt-6 border-t border-line pt-4">
                  <div className="mb-3 flex items-center justify-between font-mono text-xs text-muted tabular-nums">
                    <span className="inline-flex items-center gap-1.5">
                      <Scroll size={13} />
                      {epoch.primarySources.length} pre-{epoch.year} sources
                    </span>
                    <span>{epoch.vaultCommitment.stepCount} sealed steps</span>
                  </div>

                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      onClick={() => onEnterEpoch(epoch)}
                      className="flex h-10 flex-1 items-center justify-center gap-2 rounded-md bg-accent px-4 text-sm font-medium text-white transition-colors hover:bg-accent-hover active:translate-y-[1px]"
                    >
                      <span>Enter Portal</span>
                      <ArrowRight size={15} />
                    </button>
                    {existingSession && (
                      <button
                        type="button"
                        onClick={() => onResumeSession(existingSession)}
                        className="flex h-10 items-center justify-center rounded-md border border-line bg-surface px-3 font-mono text-xs font-medium text-ink-soft transition-colors hover:border-ink hover:text-ink"
                      >
                        Resume
                      </button>
                    )}
                  </div>
                </div>
              </motion.article>
            );
          })}
        </section>
      )}
    </main>
  );
}
