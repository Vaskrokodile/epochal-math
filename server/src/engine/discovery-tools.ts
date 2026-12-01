import { validateAndCompileExpression } from './math-tools.js';

export interface RelationCandidate {
  relation: string;
  closedFormGuess: string;
  coefficients: number[];
  basisLabels: string[];
  residual: number;
  complexity: number;
}

const DEFAULT_BASIS: Array<{ label: string; value: number }> = [
  { label: '1', value: 1 },
  { label: 'pi', value: Math.PI },
  { label: 'pi^2', value: Math.PI * Math.PI },
  { label: 'sqrt(pi)', value: Math.sqrt(Math.PI) },
  { label: 'ln(2)', value: Math.LN2 },
  { label: 'sqrt(2)', value: Math.SQRT2 },
  { label: 'e', value: Math.E },
];

function gcd(a: number, b: number): number {
  let x = Math.abs(a);
  let y = Math.abs(b);
  while (y !== 0) {
    const t = y;
    y = x % y;
    x = t;
  }
  return x || 1;
}

/**
 * Real PSLQ-inspired bounded integer relation detector.
 * Given a target constant `value` and a basis of mathematical constants,
 * finds small integers (a, c_i) such that a * value = sum(c_i * basis_i) within `tolerance`.
 */
export function runFindRelation(input: {
  value: number;
  basis?: string[];
  maxCoeff?: number;
  tolerance?: number;
}): Record<string, unknown> {
  const value = input.value;
  if (!Number.isFinite(value)) {
    throw new Error('Target value must be a finite number.');
  }
  const maxCoeff = Math.max(2, Math.min(32, Math.floor(input.maxCoeff ?? 16)));
  const tol = Math.max(1e-13, Math.min(1e-3, input.tolerance ?? 1e-6));

  const basisItems: Array<{ label: string; value: number }> =
    input.basis && input.basis.length > 0
      ? input.basis.slice(0, 8).map((expr) => ({
          label: expr,
          value: validateAndCompileExpression(expr).evaluateWith({}),
        }))
      : DEFAULT_BASIS;

  const matches: RelationCandidate[] = [];

  // 1. Direct rational multiples: a * value - c * b_i = 0  ==>  value = (c / a) * b_i
  for (let i = 0; i < basisItems.length; i++) {
    const b = basisItems[i];
    if (!Number.isFinite(b.value) || Math.abs(b.value) < 1e-12) continue;
    const ratio = value / b.value;
    for (let a = 1; a <= maxCoeff; a++) {
      const c = Math.round(ratio * a);
      if (Math.abs(c) > maxCoeff) continue;
      if (c === 0) continue;
      if (gcd(a, c) > 1) continue;
      const err = Math.abs(value - (c / a) * b.value);
      if (err <= tol) {
        const closedFormGuess =
          a === 1
            ? c === 1
              ? b.label
              : `${c} * ${b.label}`
            : c === 1
              ? `${b.label} / ${a}`
              : `(${c} * ${b.label}) / ${a}`;
        matches.push({
          relation: `${a} * x - ${c} * (${b.label}) = 0`,
          closedFormGuess,
          coefficients: [a, -c],
          basisLabels: ['x', b.label],
          residual: Number(err.toExponential(3)),
          complexity: a + Math.abs(c),
        });
      }
    }
  }

  // 2. Two-basis linear integer combinations: a * value = c1 * b_i + c2 * b_j
  const pairMax = Math.min(8, maxCoeff);
  for (let i = 0; i < basisItems.length; i++) {
    for (let j = i + 1; j < basisItems.length; j++) {
      const bi = basisItems[i];
      const bj = basisItems[j];
      for (let a = 1; a <= pairMax; a++) {
        for (let c1 = -pairMax; c1 <= pairMax; c1++) {
          if (c1 === 0) continue;
          const rem = a * value - c1 * bi.value;
          const c2 = Math.round(rem / bj.value);
          if (c2 === 0 || Math.abs(c2) > pairMax) continue;
          const err = Math.abs(value - (c1 * bi.value + c2 * bj.value) / a);
          if (err <= tol) {
            const g = gcd(gcd(a, c1), c2);
            if (g > 1) continue;
            const sign2 = c2 >= 0 ? `+ ${c2}` : `- ${Math.abs(c2)}`;
            const closedFormGuess = `(${c1} * ${bi.label} ${sign2} * ${bj.label}) / ${a}`;
            matches.push({
              relation: `${a} * x = ${c1}*(${bi.label}) ${sign2}*(${bj.label})`,
              closedFormGuess,
              coefficients: [a, -c1, -c2],
              basisLabels: ['x', bi.label, bj.label],
              residual: Number(err.toExponential(3)),
              complexity: a + Math.abs(c1) + Math.abs(c2) + 5,
            });
          }
        }
      }
    }
  }

  matches.sort((a, b) => a.complexity - b.complexity || a.residual - b.residual);
  const top = matches.slice(0, 5);

  return {
    targetValue: value,
    tolerance: tol,
    foundCount: top.length,
    bestRelation: top[0] ?? null,
    candidates: top,
  };
}

/**
 * Conjecture Falsifier: stress-tests an algebraic claim `lhs = rhs` or `lhs < rhs` / `lhs <= rhs`
 * across integers, primes, and rational points to quickly uncover counterexamples.
 */
export function runFalsifyConjecture(input: {
  lhs: string;
  rhs: string;
  comparator?: '=' | '<' | '<=' | '>' | '>=';
  variable?: string;
  domain?: 'integers' | 'primes' | 'reals';
  trials?: number;
}): Record<string, unknown> {
  const variable = input.variable ?? 'n';
  const comparator = input.comparator ?? '=';
  const domain = input.domain ?? 'integers';
  const trials = Math.max(10, Math.min(200, Math.floor(input.trials ?? 60)));

  const leftCompiled = validateAndCompileExpression(input.lhs, [variable]);
  const rightCompiled = validateAndCompileExpression(input.rhs, [variable]);

  const points: number[] = [];
  if (domain === 'primes') {
    let n = 2;
    while (points.length < trials && n < 2000) {
      let isP = true;
      for (let d = 2; d * d <= n; d++) {
        if (n % d === 0) {
          isP = false;
          break;
        }
      }
      if (isP) points.push(n);
      n++;
    }
  } else if (domain === 'reals') {
    for (let i = 1; i <= trials; i++) {
      points.push(Number(((i * 0.37) % 15 + 0.1).toFixed(4)));
    }
  } else {
    for (let i = 1; i <= trials; i++) points.push(i);
  }

  let maxAbsDiff = 0;
  for (const val of points) {
    const l = leftCompiled.evaluateWith({ [variable]: val });
    const r = rightCompiled.evaluateWith({ [variable]: val });
    if (!Number.isFinite(l) || !Number.isFinite(r)) continue;
    const diff = Math.abs(l - r);
    maxAbsDiff = Math.max(maxAbsDiff, diff);

    let holds = true;
    if (comparator === '=') holds = diff < 1e-6;
    else if (comparator === '<') holds = l < r - 1e-9;
    else if (comparator === '<=') holds = l <= r + 1e-9;
    else if (comparator === '>') holds = l > r + 1e-9;
    else if (comparator === '>=') holds = l >= r - 1e-9;

    if (!holds) {
      return {
        falsified: true,
        claim: `${input.lhs} ${comparator} ${input.rhs}`,
        domain,
        testedCount: points.indexOf(val) + 1,
        counterexample: {
          [variable]: val,
          lhsValue: Number(l.toPrecision(10)),
          rhsValue: Number(r.toPrecision(10)),
          difference: Number((l - r).toPrecision(6)),
        },
      };
    }
  }

  return {
    falsified: false,
    claim: `${input.lhs} ${comparator} ${input.rhs}`,
    domain,
    testedCount: points.length,
    maxAbsDiff: Number(maxAbsDiff.toExponential(3)),
    verdict: `Survived ${points.length} ${domain} stress tests with 0 counterexamples.`,
  };
}
