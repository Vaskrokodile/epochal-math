import { DownloadSimple, LockKey, LockKeyOpen, MagnifyingGlass, Plus, X } from '@phosphor-icons/react';
import { useState } from 'react';
import type { DifficultyLevel, EpochPublic, SessionRecord } from '@shared/types';
import { fetchReplayBundle } from '../lib/api';

interface ArenaViewProps {
  epochs: EpochPublic[];
  sessions: SessionRecord[];
  onResumeSession: (s: SessionRecord) => void;
}

export function ArenaView({ epochs, sessions, onResumeSession }: ArenaViewProps) {
  const epochMap = new Map(epochs.map((e) => [e.id, e]));
  const solvedCount = sessions.filter((s) => s.unlocked).length;
  const totalBlocked = sessions.reduce((acc, s) => acc + s.blockedFutureHits, 0);

  const exportReplay = async (sessionId: string) => {
    const replay = await fetchReplayBundle(sessionId);
    const blob = new Blob([JSON.stringify(replay, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `epochal-replay-${sessionId.slice(0, 8)}.epochal.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <main className="mx-auto max-w-[1440px] px-6 py-8">
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-line pb-6">
        <div>
          <p className="font-mono text-xs uppercase tracking-[0.18em] text-accent">
            Multi-Run Evaluation Leaderboard
          </p>
          <h1 className="mt-2 text-3xl font-medium tracking-tight text-ink">
            Temporal Benchmark Arena &amp; Session Replays
          </h1>
          <p className="mt-1.5 max-w-[65ch] text-sm text-ink-soft">
            Compare agent trajectories across eras, Iso-Morph anti-memorization runs, tool efficiency, temporal discipline, and export portable `.epochal.json` replay artifacts.
          </p>
        </div>

        <div className="grid grid-cols-3 gap-3 font-mono text-xs tabular-nums">
          <div className="rounded-md border border-line bg-surface px-4 py-2.5">
            <div className="text-muted">TOTAL RUNS</div>
            <div className="mt-0.5 text-xl font-medium text-ink">{sessions.length}</div>
          </div>
          <div className="rounded-md border border-line bg-surface px-4 py-2.5">
            <div className="text-muted">SOLVED</div>
            <div className="mt-0.5 text-xl font-medium text-verified">{solvedCount}</div>
          </div>
          <div className="rounded-md border border-line bg-surface px-4 py-2.5">
            <div className="text-muted">LEAKS BLOCKED</div>
            <div className="mt-0.5 text-xl font-medium text-amber">{totalBlocked}</div>
          </div>
        </div>
      </div>

      <div className="mt-6 overflow-x-auto rounded-md border border-line bg-surface">
        <table className="w-full text-left text-xs">
          <thead className="border-b border-line bg-bg font-mono text-[11px] uppercase tracking-wider text-muted">
            <tr>
              <th scope="col" className="px-4 py-3">Epoch &amp; Cutoff</th>
              <th scope="col" className="px-4 py-3">Agent / Model</th>
              <th scope="col" className="px-4 py-3">Mode</th>
              <th scope="col" className="px-4 py-3 text-right">Tools</th>
              <th scope="col" className="px-4 py-3 text-right">Blocked</th>
              <th scope="col" className="px-4 py-3">Vault Status</th>
              <th scope="col" className="px-4 py-3 text-right">Actions</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-line">
            {sessions.length === 0 ? (
              <tr>
                <td colSpan={7} className="px-4 py-10 text-center text-muted">
                  No temporal sessions recorded yet. Enter any Time Portal to start benchmarking.
                </td>
              </tr>
            ) : (
              sessions.map((s) => {
                const ep = epochMap.get(s.epochId);
                return (
                  <tr key={s.id} className="hover:bg-bg/60">
                    <td className="px-4 py-3">
                      <div className="font-medium text-ink">{ep?.title ?? s.epochId}</div>
                      <div className="font-mono text-[11px] text-muted">
                        CUTOFF {s.cutoffYear} · {s.id.slice(0, 8)}
                      </div>
                    </td>
                    <td className="px-4 py-3 font-mono text-ink-soft">{s.modelName}</td>
                    <td className="px-4 py-3 font-mono">
                      <div className="flex flex-wrap gap-1">
                        {s.isomorphMode ? (
                          <span className="rounded bg-accent/10 px-2 py-0.5 text-[10px] text-accent">
                            ISO-MORPH
                          </span>
                        ) : (
                          <span className="rounded bg-surface-subtle px-2 py-0.5 text-[10px] text-ink-soft">
                            HISTORICAL
                          </span>
                        )}
                        {s.ablatedNodeIds.length > 0 && (
                          <span className="rounded bg-amber/10 px-2 py-0.5 text-[10px] text-amber">
                            ABLATED
                          </span>
                        )}
                      </div>
                    </td>
                    <td className="px-4 py-3 text-right font-mono tabular-nums">{s.toolCallCount}</td>
                    <td className="px-4 py-3 text-right font-mono tabular-nums">{s.blockedFutureHits}</td>
                    <td className="px-4 py-3">
                      <span
                        className={`inline-flex items-center gap-1 rounded px-2 py-0.5 font-mono text-[11px] ${
                          s.unlocked ? 'bg-verified/10 text-verified' : 'bg-amber/10 text-amber'
                        }`}
                      >
                        {s.unlocked ? <LockKeyOpen size={12} /> : <LockKey size={12} />}
                        {s.unlocked ? 'UNLOCKED' : 'SEALED'}
                      </span>
                    </td>
                    <td className="px-4 py-3 text-right">
                      <div className="inline-flex items-center gap-2">
                        <button
                          type="button"
                          onClick={() => onResumeSession(s)}
                          className="rounded border border-line bg-bg px-2.5 py-1 font-mono text-[11px] text-ink hover:border-accent"
                        >
                          Open
                        </button>
                        <button
                          type="button"
                          onClick={() => void exportReplay(s.id)}
                          className="inline-flex items-center gap-1 rounded border border-line bg-bg px-2.5 py-1 font-mono text-[11px] text-ink-soft hover:border-ink hover:text-ink"
                        >
                          <DownloadSimple size={12} />
                          <span>.epochal</span>
                        </button>
                      </div>
                    </td>
                  </tr>
                );
              })
            )}
          </tbody>
        </table>
      </div>
    </main>
  );
}

interface CustomEpochModalProps {
  open: boolean;
  onClose: () => void;
  onCreate: (payload: {
    title: string;
    year: number;
    location: string;
    difficulty: DifficultyLevel;
    equationLatex: string;
    problemStatement: string;
    historicalSetting: string;
    targetClosedForm: string;
    reverseEngineerInsight: string;
    isOpenFrontier: boolean;
    anachronismKeywords: string[];
  }) => Promise<void>;
}

export function CustomEpochModal({ open, onClose, onCreate }: CustomEpochModalProps) {
  const [title, setTitle] = useState('Collatz Stopping Time Conjecture');
  const [year, setYear] = useState(1937);
  const [location, setLocation] = useState('Hamburg');
  const [equationLatex, setEquationLatex] = useState('T(n) = \\begin{cases} n/2 & 2\\mid n \\\\ 3n+1 & 2\\nmid n \\end{cases}');
  const [problemStatement, setProblemStatement] = useState(
    'Investigate whether every positive integer trajectory under T(n) eventually reaches 1, and formulate a stopping-time heuristic.',
  );
  const [historicalSetting, setHistoricalSetting] = useState(
    'In 1937 Lothar Collatz posed the 3n+1 iteration problem in his notebook, opening one of the most notorious open problems in number theory.',
  );
  const [targetClosedForm, setTargetClosedForm] = useState('open-frontier');
  const [reverseEngineerInsight, setReverseEngineerInsight] = useState(
    'Average logarithmic drift per odd-even cycle is log(3/4) < 0, predicting almost all orbits descend, yet no proof rules out divergent orbits or non-trivial cycles.',
  );
  const [isOpenFrontier, setIsOpenFrontier] = useState(true);
  const [saving, setSaving] = useState(false);

  if (!open) return null;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-ink/40 p-4 backdrop-blur-xs">
      <div
        role="dialog"
        aria-modal="true"
        aria-label="Create custom temporal epoch"
        className="max-h-[90vh] w-full max-w-2xl overflow-y-auto rounded-md border border-line bg-surface p-6"
      >
        <div className="flex items-center justify-between border-b border-line pb-3">
          <div>
            <h2 className="text-lg font-medium text-ink">Author Custom / Open-Frontier Epoch</h2>
            <p className="text-xs text-muted">
              Add a new historical equation or unsolved modern conjecture directly into the Time Portal.
            </p>
          </div>
          <button type="button" onClick={onClose} aria-label="Close modal" className="p-1 text-muted hover:text-ink">
            <X size={18} />
          </button>
        </div>

        <form
          onSubmit={async (e) => {
            e.preventDefault();
            setSaving(true);
            try {
              await onCreate({
                title,
                year,
                location,
                difficulty: 'Frontier',
                equationLatex,
                problemStatement,
                historicalSetting,
                targetClosedForm,
                reverseEngineerInsight,
                isOpenFrontier,
                anachronismKeywords: [],
              });
              onClose();
            } finally {
              setSaving(false);
            }
          }}
          className="mt-4 space-y-3.5 text-xs"
        >
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
            <div className="sm:col-span-2">
              <label htmlFor="ce-title" className="block font-medium text-ink">Title</label>
              <input id="ce-title" value={title} onChange={(e) => setTitle(e.target.value)} required className="mt-1 h-9 w-full rounded border border-line bg-bg px-3 text-ink" />
            </div>
            <div>
              <label htmlFor="ce-year" className="block font-medium text-ink">Cutoff Year</label>
              <input id="ce-year" type="number" value={year} onChange={(e) => setYear(Number(e.target.value))} required className="mt-1 h-9 w-full rounded border border-line bg-bg px-3 font-mono text-ink" />
            </div>
          </div>

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <div>
              <label htmlFor="ce-loc" className="block font-medium text-ink">Location</label>
              <input id="ce-loc" value={location} onChange={(e) => setLocation(e.target.value)} required className="mt-1 h-9 w-full rounded border border-line bg-bg px-3 text-ink" />
            </div>
            <div>
              <label htmlFor="ce-target" className="block font-medium text-ink">Target Closed Form</label>
              <input id="ce-target" value={targetClosedForm} onChange={(e) => setTargetClosedForm(e.target.value)} required className="mt-1 h-9 w-full rounded border border-line bg-bg px-3 font-mono text-ink" />
            </div>
          </div>

          <div>
            <label htmlFor="ce-latex" className="block font-medium text-ink">Equation (LaTeX)</label>
            <input id="ce-latex" value={equationLatex} onChange={(e) => setEquationLatex(e.target.value)} required className="mt-1 h-9 w-full rounded border border-line bg-bg px-3 font-mono text-ink" />
          </div>

          <div>
            <label htmlFor="ce-prob" className="block font-medium text-ink">Problem Statement</label>
            <textarea id="ce-prob" rows={2} value={problemStatement} onChange={(e) => setProblemStatement(e.target.value)} required className="mt-1 w-full rounded border border-line bg-bg p-2.5 text-ink" />
          </div>

          <div>
            <label htmlFor="ce-hist" className="block font-medium text-ink">Historical Setting</label>
            <textarea id="ce-hist" rows={2} value={historicalSetting} onChange={(e) => setHistoricalSetting(e.target.value)} required className="mt-1 w-full rounded border border-line bg-bg p-2.5 text-ink" />
          </div>

          <div>
            <label htmlFor="ce-rev" className="block font-medium text-ink">Sealed Reverse-Engineering Insight</label>
            <textarea id="ce-rev" rows={2} value={reverseEngineerInsight} onChange={(e) => setReverseEngineerInsight(e.target.value)} required className="mt-1 w-full rounded border border-line bg-bg p-2.5 text-ink" />
          </div>

          <label className="flex items-center gap-2 text-ink-soft">
            <input type="checkbox" checked={isOpenFrontier} onChange={(e) => setIsOpenFrontier(e.target.checked)} className="accent-accent" />
            <span>Open Frontier Conjecture (unsolved modern research sandbox mode)</span>
          </label>

          <div className="flex justify-end gap-2 border-t border-line pt-4">
            <button type="button" onClick={onClose} className="h-9 rounded border border-line bg-surface px-4 text-ink-soft">
              Cancel
            </button>
            <button type="submit" disabled={saving} className="flex h-9 items-center gap-1.5 rounded bg-accent px-4 font-medium text-white hover:bg-accent-hover disabled:opacity-50">
              <Plus size={14} />
              <span>{saving ? 'Sealing Vault...' : 'Create & Seal Epoch'}</span>
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}

interface CommandPaletteProps {
  open: boolean;
  onClose: () => void;
  epochs: EpochPublic[];
  onSelectEpoch: (ep: EpochPublic) => void;
  onNavigate: (view: 'catalog' | 'portal' | 'trainer' | 'arena') => void;
}

export function CommandPalette({ open, onClose, epochs, onSelectEpoch, onNavigate }: CommandPaletteProps) {
  const [query, setQuery] = useState('');
  if (!open) return null;

  const q = query.trim().toLowerCase();
  const filtered = epochs.filter(
    (e) =>
      !q ||
      e.title.toLowerCase().includes(q) ||
      String(e.year).includes(q) ||
      e.location.toLowerCase().includes(q),
  );

  return (
    <div className="fixed inset-0 z-50 flex items-start justify-center bg-ink/40 pt-24 p-4 backdrop-blur-xs" onClick={onClose}>
      <div
        role="dialog"
        aria-modal="true"
        aria-label="Quick command palette"
        className="w-full max-w-lg rounded-md border border-line bg-surface shadow-lg"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center gap-2 border-b border-line px-3.5 py-2.5">
          <MagnifyingGlass size={16} className="text-muted" />
          <input
            autoFocus
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Jump to any historical epoch, year, or view..."
            className="w-full bg-transparent text-sm text-ink placeholder:text-muted focus:outline-none"
          />
          <kbd className="rounded border border-line px-1.5 py-0.5 font-mono text-[10px] text-muted">ESC</kbd>
        </div>

        <div className="max-h-80 overflow-y-auto p-2">
          <div className="px-2 py-1 font-mono text-[10px] uppercase tracking-wider text-muted">Views</div>
          {(['catalog', 'trainer', 'arena'] as const).map((v) => (
            <button
              key={v}
              type="button"
              onClick={() => {
                onNavigate(v);
                onClose();
              }}
              className="flex w-full items-center justify-between rounded px-2.5 py-2 text-left text-xs text-ink hover:bg-bg"
            >
              <span>Go to {v === 'catalog' ? 'Time Portals' : v === 'trainer' ? 'WebGPU Lab' : 'Benchmark Arena'}</span>
              <span className="font-mono text-[10px] text-muted">VIEW</span>
            </button>
          ))}

          <div className="mt-2 px-2 py-1 font-mono text-[10px] uppercase tracking-wider text-muted">
            Historical Epochs ({filtered.length})
          </div>
          {filtered.map((ep) => (
            <button
              key={ep.id}
              type="button"
              onClick={() => {
                onSelectEpoch(ep);
                onClose();
              }}
              className="flex w-full items-center justify-between rounded px-2.5 py-2 text-left text-xs text-ink hover:bg-bg"
            >
              <span>{ep.title}</span>
              <span className="font-mono text-[11px] text-accent">{ep.year}</span>
            </button>
          ))}
        </div>
      </div>
    </div>
  );
}
