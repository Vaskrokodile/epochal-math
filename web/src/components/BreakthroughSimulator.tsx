import { Play, ArrowCounterClockwise } from '@phosphor-icons/react';
import { useEffect, useState } from 'react';
import type { EpochId } from '@shared/types';

interface BreakthroughSimulatorProps {
  epochId: EpochId;
}

function BaselSimulator() {
  const [terms, setTerms] = useState(4);
  const xs: number[] = [];
  for (let i = -30; i <= 30; i++) xs.push((i / 30) * 3.1 * Math.PI);

  const sinc = (x: number) => (Math.abs(x) < 1e-6 ? 1 : Math.sin(x) / x);
  const prod = (x: number) => {
    let p = 1;
    for (let k = 1; k <= terms; k++) {
      p *= 1 - (x * x) / (k * k * Math.PI * Math.PI);
    }
    return Math.max(-1.2, Math.min(1.5, p));
  };

  let partialSum = 0;
  for (let k = 1; k <= terms; k++) partialSum += 1 / (k * k);
  const exact = (Math.PI * Math.PI) / 6;

  const toPath = (fn: (x: number) => number) =>
    xs
      .map((x, idx) => {
        const px = 24 + (idx / (xs.length - 1)) * 592;
        const py = 120 - fn(x) * 80;
        return `${idx === 0 ? 'M' : 'L'} ${px.toFixed(1)} ${py.toFixed(1)}`;
      })
      .join(' ');

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <label className="flex items-center gap-3 font-mono text-xs text-ink">
          <span>Product Factors M = {terms}</span>
          <input
            type="range"
            min={1}
            max={20}
            value={terms}
            onChange={(e) => setTerms(Number(e.target.value))}
            className="w-40 accent-accent"
          />
        </label>
        <div className="font-mono text-xs text-ink-soft tabular-nums">
          Partial sum S_{terms} = <strong className="text-accent">{partialSum.toFixed(6)}</strong> vs π²/6 = {exact.toFixed(6)}
        </div>
      </div>

      <svg viewBox="0 0 640 180" className="w-full rounded border border-line bg-bg" role="img" aria-label="Euler infinite product approximation of sinc">
        <line x1={24} x2={616} y1={120} y2={120} stroke="#CBD5E1" />
        <line x1={320} x2={320} y1={16} y2={164} stroke="#CBD5E1" />
        <path d={toPath(sinc)} fill="none" stroke="#94A3B8" strokeWidth="2" strokeDasharray="4 4" />
        <path d={toPath(prod)} fill="none" stroke="#1E3A8A" strokeWidth="2.2" />
        <text x={32} y={28} fontSize="11" fontFamily="JetBrains Mono" fill="#64748B">
          Dashed: sin(x)/x · Solid: Π(1 - x²/k²π²)
        </text>
      </svg>
    </div>
  );
}

function BrachistochroneSimulator() {
  const [running, setRunning] = useState(false);
  const [t, setT] = useState(0);

  useEffect(() => {
    if (!running) return;
    let raf = 0;
    const start = performance.now();
    const tick = (now: number) => {
      const elapsed = (now - start) / 1000;
      setT(Math.min(1.4, elapsed));
      if (elapsed < 1.4) raf = requestAnimationFrame(tick);
      else setRunning(false);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [running]);

  // Exact finish times (seconds) for (0,0) -> (pi, 2) under g=9.81
  const tCycloid = 1.003;
  const tCircle = 1.051;
  const tParabola = 1.148;
  const tLine = 1.186;

  const pCyc = Math.min(1, t / tCycloid);
  const pCir = Math.min(1, t / tCircle);
  const pPar = Math.min(1, t / tParabola);
  const pLin = Math.min(1, t / tLine);

  const cycPt = (frac: number) => {
    const th = frac * Math.PI;
    return { x: 40 + ((th - Math.sin(th)) / Math.PI) * 520, y: 24 + ((1 - Math.cos(th)) / 2) * 140 };
  };
  const linePt = (frac: number) => ({ x: 40 + frac * 520, y: 24 + frac * 140 });
  const paraPt = (frac: number) => ({ x: 40 + frac * 520, y: 24 + Math.sqrt(frac) * 140 });
  const circPt = (frac: number) => {
    const a = frac * (Math.PI / 2);
    return { x: 40 + Math.sin(a) * 520, y: 24 + (1 - Math.cos(a)) * 140 };
  };

  const makeCurve = (fn: (f: number) => { x: number; y: number }) =>
    Array.from({ length: 40 }, (_, i) => {
      const p = fn(i / 39);
      return `${i === 0 ? 'M' : 'L'} ${p.x.toFixed(1)} ${p.y.toFixed(1)}`;
    }).join(' ');

  const bCyc = cycPt(pCyc);
  const bCir = circPt(pCir);
  const bPar = paraPt(pPar);
  const bLin = linePt(pLin);

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => {
              setT(0);
              setRunning(true);
            }}
            className="flex h-8 items-center gap-1.5 rounded bg-accent px-3 text-xs font-medium text-white hover:bg-accent-hover"
          >
            <Play size={13} weight="fill" />
            <span>Drop All 4 Beads</span>
          </button>
          <button
            type="button"
            onClick={() => {
              setRunning(false);
              setT(0);
            }}
            className="flex h-8 items-center gap-1 rounded border border-line bg-surface px-2.5 text-xs text-ink-soft"
          >
            <ArrowCounterClockwise size={13} />
            <span>Reset</span>
          </button>
        </div>
        <div className="flex flex-wrap gap-3 font-mono text-[11px] tabular-nums">
          <span className="text-accent">Cycloid: {Math.min(t, tCycloid).toFixed(3)}s</span>
          <span className="text-verified">Circle (Galileo): {Math.min(t, tCircle).toFixed(3)}s</span>
          <span className="text-amber">Parabola: {Math.min(t, tParabola).toFixed(3)}s</span>
          <span className="text-muted">Line: {Math.min(t, tLine).toFixed(3)}s</span>
        </div>
      </div>

      <svg viewBox="0 0 600 185" className="w-full rounded border border-line bg-bg" role="img" aria-label="Brachistochrone gravity descent race">
        <path d={makeCurve(linePt)} fill="none" stroke="#94A3B8" strokeWidth="1.5" strokeDasharray="3 3" />
        <path d={makeCurve(paraPt)} fill="none" stroke="#D97706" strokeWidth="1.5" />
        <path d={makeCurve(circPt)} fill="none" stroke="#15803D" strokeWidth="1.6" />
        <path d={makeCurve(cycPt)} fill="none" stroke="#1E3A8A" strokeWidth="2.4" />
        <circle cx={bLin.x} cy={bLin.y} r={5} fill="#64748B" />
        <circle cx={bPar.x} cy={bPar.y} r={5} fill="#D97706" />
        <circle cx={bCir.x} cy={bCir.y} r={5} fill="#15803D" />
        <circle cx={bCyc.x} cy={bCyc.y} r={6.5} fill="#1E3A8A" />
      </svg>
    </div>
  );
}

function KonigsbergSimulator() {
  const [extraBridge, setExtraBridge] = useState(false);
  const degrees = extraBridge
    ? { A: 5, B: 4, C: 4, D: 3 }
    : { A: 5, B: 3, C: 3, D: 3 };
  const oddCount = Object.values(degrees).filter((d) => d % 2 === 1).length;

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <button
          type="button"
          onClick={() => setExtraBridge((v) => !v)}
          className="h-8 rounded bg-accent px-3 text-xs font-medium text-white hover:bg-accent-hover"
        >
          {extraBridge ? 'Remove 8th Bridge (B–C)' : 'Build 8th Bridge (B–C) to Flip Parity'}
        </button>
        <div className="font-mono text-xs tabular-nums">
          Odd-degree landmasses:{' '}
          <strong className={oddCount <= 2 ? 'text-verified' : 'text-danger'}>
            {oddCount} ({oddCount <= 2 ? 'WALK POSSIBLE' : 'IMPOSSIBLE'})
          </strong>
        </div>
      </div>

      <div className="grid grid-cols-4 gap-2">
        {(['A', 'B', 'C', 'D'] as const).map((node) => {
          const deg = degrees[node];
          const isOdd = deg % 2 === 1;
          return (
            <div
              key={node}
              className={`rounded border p-3 text-center font-mono ${
                isOdd ? 'border-amber/40 bg-amber/10' : 'border-verified/40 bg-verified/10'
              }`}
            >
              <div className="text-xs text-muted">Region {node}</div>
              <div className="mt-0.5 text-lg font-medium text-ink">deg = {deg}</div>
              <div className={`text-[10px] ${isOdd ? 'text-amber' : 'text-verified'}`}>
                {isOdd ? 'ODD (Endpoint only)' : 'EVEN (Balanced)'}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

function CantorDiagonalSimulator() {
  const [rows] = useState([
    '0.451902',
    '0.148321',
    '0.724890',
    '0.319472',
    '0.805146',
    '0.662394',
  ]);
  const antiDigits = rows.map((r, i) => {
    const ch = r[i + 2] ?? '0';
    return ch === '4' ? '5' : '4';
  });

  return (
    <div className="space-y-2.5 font-mono text-xs">
      <div className="text-ink-soft">
        Every row r_n has its n-th digit highlighted; flipping 4 ↔ 5 constructs a real absent from every row:
      </div>
      <div className="grid grid-cols-1 gap-1 sm:grid-cols-2">
        {rows.map((r, idx) => (
          <div key={idx} className="rounded border border-line bg-bg px-3 py-1.5">
            <span className="mr-2 text-muted">r_{idx + 1} =</span>
            <span>0.</span>
            {r.slice(2).split('').map((d, j) => (
              <span
                key={j}
                className={j === idx ? 'mx-0.5 rounded bg-accent px-1 text-white' : ''}
              >
                {d}
              </span>
            ))}
          </div>
        ))}
      </div>
      <div className="rounded border border-verified/40 bg-verified/10 px-3 py-2 text-verified">
        Constructed anti-diagonal x = 0.{antiDigits.join('')}... (differs from every r_n at position n!)
      </div>
    </div>
  );
}

function GenericEquationLab({ epochId }: { epochId: EpochId }) {
  const [param, setParam] = useState(6);

  if (epochId === 'depressed-cubic-1535') {
    const p = param;
    const q = 20;
    const disc = Math.sqrt((q / 2) ** 2 + (p / 3) ** 3);
    const x = Math.cbrt(q / 2 + disc) + Math.cbrt(q / 2 - disc);
    return (
      <div className="space-y-2 font-mono text-xs">
        <label className="flex items-center gap-3">
          <span>Parameter p = {p} (q = 20)</span>
          <input type="range" min={1} max={18} value={p} onChange={(e) => setParam(Number(e.target.value))} className="accent-accent" />
        </label>
        <div className="rounded border border-line bg-bg p-3 tabular-nums">
          x³ + {p}x = 20 → root x = <strong className="text-accent">{x.toFixed(6)}</strong> | residual |x³+px-q| ={' '}
          <strong className="text-verified">{Math.abs(x ** 3 + p * x - q).toExponential(2)}</strong>
        </div>
      </div>
    );
  }

  if (epochId === 'gaussian-integral-1778') {
    const R = param / 3;
    const diskArea = Math.PI * (1 - Math.exp(-R * R));
    return (
      <div className="space-y-2 font-mono text-xs">
        <label className="flex items-center gap-3">
          <span>Polar Disk Radius R = {R.toFixed(2)}</span>
          <input type="range" min={1} max={15} value={param} onChange={(e) => setParam(Number(e.target.value))} className="accent-accent" />
        </label>
        <div className="rounded border border-line bg-bg p-3 tabular-nums">
          ∬_(r≤R) e^(-r²) r dr dθ = <strong className="text-accent">{diskArea.toFixed(6)}</strong> → π ({Math.PI.toFixed(6)}) | √Area ={' '}
          <strong className="text-verified">{Math.sqrt(diskArea).toFixed(6)}</strong>
        </div>
      </div>
    );
  }

  if (epochId === 'polyhedron-1750') {
    const solids = [
      { name: 'Tetrahedron', V: 4, E: 6, F: 4 },
      { name: 'Cube', V: 8, E: 12, F: 6 },
      { name: 'Octahedron', V: 6, E: 12, F: 8 },
      { name: 'Dodecahedron', V: 20, E: 30, F: 12 },
      { name: 'Icosahedron', V: 12, E: 30, F: 20 },
    ];
    return (
      <div className="grid grid-cols-2 gap-2 sm:grid-cols-5 font-mono text-xs tabular-nums">
        {solids.map((s) => (
          <div key={s.name} className="rounded border border-line bg-bg p-2.5">
            <div className="font-medium text-ink">{s.name}</div>
            <div className="mt-1 text-muted">V={s.V} E={s.E} F={s.F}</div>
            <div className="mt-1 text-verified">V-E+F = {s.V - s.E + s.F}</div>
          </div>
        ))}
      </div>
    );
  }

  // Prime / Fermat / Quadratic Reciprocity live checker
  const primes = [3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41];
  return (
    <div className="grid grid-cols-3 gap-2 sm:grid-cols-6 font-mono text-xs tabular-nums">
      {primes.map((p) => {
        const mod4 = p % 4;
        return (
          <div
            key={p}
            className={`rounded border p-2 text-center ${
              mod4 === 1 ? 'border-verified/40 bg-verified/10 text-verified' : 'border-line bg-bg text-ink-soft'
            }`}
          >
            <div className="text-sm font-medium">p = {p}</div>
            <div className="text-[10px]">{mod4 === 1 ? '1 mod 4 (a²+b²)' : '3 mod 4 (flip)'}</div>
          </div>
        );
      })}
    </div>
  );
}

export function BreakthroughSimulator({ epochId }: BreakthroughSimulatorProps) {
  return (
    <section className="rounded-md border border-line bg-surface p-5">
      <div className="mb-3 flex items-center justify-between">
        <div>
          <h3 className="text-sm font-medium text-ink">Interactive Breakthrough Lab</h3>
          <p className="text-xs text-muted">
            Manipulate the exact mathematical mechanism behind this epoch’s discovery in real time.
          </p>
        </div>
        <span className="rounded bg-accent/10 px-2 py-0.5 font-mono text-[11px] text-accent">
          LIVE SIMULATOR
        </span>
      </div>

      {epochId === 'basel-1734' && <BaselSimulator />}
      {epochId === 'brachistochrone-1696' && <BrachistochroneSimulator />}
      {epochId === 'konigsberg-1735' && <KonigsbergSimulator />}
      {epochId === 'cantor-diagonal-1890' && <CantorDiagonalSimulator />}
      {epochId !== 'basel-1734' &&
        epochId !== 'brachistochrone-1696' &&
        epochId !== 'konigsberg-1735' &&
        epochId !== 'cantor-diagonal-1890' && <GenericEquationLab epochId={epochId} />}
    </section>
  );
}
