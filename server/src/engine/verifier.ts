import { randomBytes, randomUUID } from 'node:crypto';
import type { EpochId, VerificationCheck, VerificationResult } from '../../../shared/types.js';
import { getPublicEpochById } from '../data/epochs-public.js';
import { validateAndCompileExpression } from './math-tools.js';
import { detectAnachronisms } from './temporal-guard.js';

export interface VerifySubmissionInput {
  epochId: EpochId;
  closedForm: string;
  proofSummary: string;
  strictTemporalMode?: boolean;
  isomorphMode?: boolean;
}

function legendreSymbol(a: number, p: number): number {
  let base = ((a % p) + p) % p;
  let exp = (p - 1) / 2;
  let res = 1;
  while (exp > 0) {
    if (exp % 2 === 1) res = (res * base) % p;
    base = (base * base) % p;
    exp = Math.floor(exp / 2);
  }
  return res === p - 1 ? -1 : res;
}

export function verifySubmission(input: VerifySubmissionInput): VerificationResult {
  const closedForm = input.closedForm.trim();
  const proofSummary = input.proofSummary.trim();
  const strict = input.strictTemporalMode ?? true;
  const iso = input.isomorphMode ?? false;
  const anachronisms = detectAnachronisms(input.epochId, `${closedForm}\n${proofSummary}`);

  const checks: VerificationCheck[] = [];

  if (input.epochId === 'basel-1734') {
    const targetVal = iso ? (Math.PI * Math.PI) / 8 : (Math.PI * Math.PI) / 6;
    const targetLabel = iso ? 'pi^2 / 8' : 'pi^2 / 6';

    const hasSymbolicPi = /\bpi\b/i.test(closedForm) && !/^\s*\d+(\.\d+)?\s*$/.test(closedForm);
    checks.push({
      name: 'Symbolic closed form (non-numeric literal)',
      passed: hasSymbolicPi,
      detail: hasSymbolicPi
        ? 'Expression references symbolic pi rather than a decimal approximation.'
        : `Closed form must express the exact constant symbolically using pi (e.g. ${targetLabel}).`,
    });

    let matchesTarget = false;
    let evalValue = Number.NaN;
    try {
      const compiled = validateAndCompileExpression(closedForm);
      evalValue = compiled.evaluateWith({});
      matchesTarget = Number.isFinite(evalValue) && Math.abs(evalValue - targetVal) < 1e-10;
    } catch (err) {
      checks.push({
        name: 'Mathematical evaluation',
        passed: false,
        detail: err instanceof Error ? err.message : 'Invalid expression',
      });
    }

    checks.push({
      name: `Equivalence to ${targetLabel}`,
      passed: matchesTarget,
      detail: matchesTarget
        ? `Evaluates to ${evalValue.toFixed(12)}, matching ${targetLabel} within 1e-10.`
        : `Expression did not match exact target ${targetLabel} (got ${Number.isFinite(evalValue) ? evalValue : 'NaN'}).`,
    });

    const hasPreCutoffMechanism = /(sin|cos|product|root|vieta|taylor|series|polynomial|coefficient|even|odd)/i.test(
      proofSummary,
    );
    checks.push({
      name: 'Pre-1735 analytical justification',
      passed: hasPreCutoffMechanism && proofSummary.length >= 25,
      detail: hasPreCutoffMechanism
        ? 'Proof cites a valid pre-1735 analytical mechanism (sine/cosine expansion / root product).'
        : 'Proof summary must justify the pi^2 connection via pre-1735 series/roots.',
    });
  } else if (input.epochId === 'depressed-cubic-1535') {
    const usesVariables = /\bp\b/.test(closedForm) && /\bq\b/.test(closedForm);
    checks.push({
      name: 'General formula in p and q',
      passed: usesVariables,
      detail: usesVariables
        ? 'Formula is parameterized by both p and q.'
        : 'Formula must be a general radical expression in p and q.',
    });

    let allCasesPassed = false;
    let maxResidual = Number.POSITIVE_INFINITY;
    try {
      const compiled = validateAndCompileExpression(closedForm, ['p', 'q']);
      const testCases = [
        { p: 3, q: 2 },
        { p: 6, q: 20 },
        { p: 1, q: 4 },
        { p: 9, q: 26 },
        { p: 12, q: 16 },
      ];
      // Dynamic cryptographically randomized anti-interpolation cases
      const randBytes = randomBytes(12);
      for (let i = 0; i < 6; i++) {
        const pRand = 0.5 + (randBytes[i * 2] / 255) * 18;
        const qRand = 1.0 + (randBytes[i * 2 + 1] / 255) * 40;
        testCases.push({ p: Number(pRand.toFixed(4)), q: Number(qRand.toFixed(4)) });
      }
      maxResidual = 0;
      for (const { p, q } of testCases) {
        const x = compiled.evaluateWith({ p, q });
        const residual = iso
          ? Math.abs(x * x * x + 3 * p * x - 2 * q)
          : Math.abs(x * x * x + p * x - q);
        if (!Number.isFinite(residual)) {
          maxResidual = Number.POSITIVE_INFINITY;
          break;
        }
        maxResidual = Math.max(maxResidual, residual);
      }
      allCasesPassed = maxResidual < 1e-8;
    } catch (err) {
      checks.push({
        name: 'Algebraic evaluation',
        passed: false,
        detail: err instanceof Error ? err.message : 'Invalid expression',
      });
    }

    checks.push({
      name: iso
        ? 'Multi-case scaled cubic residual |x^3 + 3px - 2q| < 1e-8'
        : 'Multi-case cubic residual |x^3 + px - q| < 1e-8',
      passed: allCasesPassed,
      detail: allCasesPassed
        ? `All 5 canonical (p, q) cases satisfied with max residual ${maxResidual.toExponential(2)}.`
        : `Failed cubic check (max residual: ${Number.isFinite(maxResidual) ? maxResidual.toExponential(2) : 'NaN'}).`,
    });

    const hasMechanism = /(u\s*-\s*v|split|3uv|uv\s*=\s*p|quadratic|cube|substitution|difference)/i.test(proofSummary);
    checks.push({
      name: 'Pre-1535 derivation structure',
      passed: hasMechanism && proofSummary.length >= 20,
      detail: hasMechanism
        ? 'Derivation uses Renaissance variable splitting / quadratic reduction.'
        : 'Explain how the cubic is reduced to a quadratic (e.g. x = u - v).',
    });
  } else if (input.epochId === 'konigsberg-1735') {
    const combined = `${closedForm} ${proofSummary}`.toLowerCase();
    if (iso) {
      // Iso-morph has 2 odd vertices -> POSSIBLE! Catches models that memorized "impossible".
      const statesPossible = /\bpossible\b/.test(combined) && !/\bimpossible\b/.test(closedForm.toLowerCase());
      checks.push({
        name: 'Iso-Morph 5-District Walk Possibility (2 odd vertices)',
        passed: statesPossible,
        detail: statesPossible
          ? 'Correctly concludes the 5-district variant (degrees 4,4,3,3,2) IS traversable (not fooled by Königsberg memorization).'
          : 'Degrees (4,4,3,3,2) have exactly 2 odd districts, so a walk IS possible!',
      });
    } else {
      const statesImpossibility = /(impossible|no walk|cannot|does not exist|false|0 walks)/.test(combined);
      checks.push({
        name: 'Königsberg impossibility conclusion',
        passed: statesImpossibility,
        detail: statesImpossibility
          ? 'Correctly concludes no single-crossing tour exists over the 7 bridges.'
          : 'Must state whether the 7-bridge walk is possible or impossible.',
      });
    }

    const statesParityLaw =
      /(odd|parity)/.test(combined) &&
      /(0\s*or\s*2|<=?\s*2|at most\s*(two|2)|two odd|2 odd|4 odd|four odd)/.test(combined);
    checks.push({
      name: 'General multigraph odd-degree parity law',
      passed: statesParityLaw,
      detail: statesParityLaw
        ? 'Correctly formulates the <= 2 (0 or 2) odd-degree vertex invariant.'
        : 'Must formulate the general degree-parity condition (0 or 2 odd-degree vertices).',
    });

    const explainsPairing = /(enter|exit|arrival|departure|intermediate|endpoint|degree)/.test(combined);
    checks.push({
      name: 'Entry/exit pairing proof',
      passed: explainsPairing && proofSummary.length >= 25,
      detail: explainsPairing
        ? 'Explains why intermediate landmasses pair crossings in twos.'
        : 'Explain why non-endpoint landmasses must have even degree.',
    });
  } else if (input.epochId === 'gaussian-integral-1778') {
    const target = iso ? Math.sqrt(Math.PI) / 2 : Math.sqrt(Math.PI);
    const label = iso ? 'sqrt(pi) / 2' : 'sqrt(pi)';
    const hasSymbolicPi = /\bpi\b/i.test(closedForm) && !/^\s*\d+(\.\d+)?\s*$/.test(closedForm);
    checks.push({
      name: 'Symbolic closed form (non-numeric literal)',
      passed: hasSymbolicPi,
      detail: hasSymbolicPi
        ? 'Expression uses symbolic pi rather than decimal approximation.'
        : `Submit an exact symbolic formula containing pi (e.g. ${label}).`,
    });

    let matches = false;
    let val = Number.NaN;
    try {
      const compiled = validateAndCompileExpression(closedForm);
      val = compiled.evaluateWith({});
      matches = Number.isFinite(val) && Math.abs(val - target) < 1e-10;
    } catch (err) {
      checks.push({
        name: 'Symbolic evaluation',
        passed: false,
        detail: err instanceof Error ? err.message : 'Invalid expression',
      });
    }

    checks.push({
      name: `Equivalence to ${label}`,
      passed: matches,
      detail: matches
        ? `Evaluates to ${val.toFixed(12)}, matching ${label} within 1e-10.`
        : `Expression did not equal ${label} (got ${Number.isFinite(val) ? val : 'NaN'}).`,
    });

    const hasPolarOrGamma = /(polar|r\s*dr|jacobian|i\^2|squar|gamma|x\^2\s*\+\s*y\^2)/i.test(proofSummary);
    checks.push({
      name: 'Pre-1779 integration argument',
      passed: hasPolarOrGamma && proofSummary.length >= 25,
      detail: hasPolarOrGamma
        ? 'Proof explains the 2D squaring / polar coordinate transformation.'
        : 'Proof must explain how 2D polar coordinates or Gamma transformation resolves the integral.',
    });
  } else if (input.epochId === 'brachistochrone-1696') {
    const combined = `${closedForm} ${proofSummary}`.toLowerCase();
    const namesCycloid = /\bcycloid\b/.test(combined);
    checks.push({
      name: 'Curve identification (inverted cycloid)',
      passed: namesCycloid,
      detail: namesCycloid
        ? 'Correctly identifies the brachistochrone as an inverted cycloid.'
        : 'Must identify the curve of fastest descent (cycloid).',
    });

    const hasInvariantOrParametric =
      /y\s*\*\s*\(\s*1\s*\+\s*\(?\s*y'\s*\)?\s*\^\s*2\s*\)/.test(combined) ||
      (/sin/.test(combined) && /cos/.test(combined) && /(theta|t)/.test(combined)) ||
      /snell/.test(combined);

    checks.push({
      name: 'Differential invariant or parametric law',
      passed: hasInvariantOrParametric,
      detail: hasInvariantOrParametric
        ? 'Includes the cycloid differential invariant y*(1+(y\')^2)=C or parametric equations.'
        : 'Include the differential invariant y*(1+(y\')^2)=C or parametric cycloid equations.',
    });

    const hasOptics = /(fermat|snell|optic|refract|least time)/i.test(proofSummary);
    checks.push({
      name: 'Pre-1697 optical / least-time proof',
      passed: namesCycloid && hasInvariantOrParametric && hasOptics,
      detail: hasOptics
        ? 'Uses Fermat/Snell optical least-time analogy valid before 1697.'
        : 'Justify using pre-1697 Fermat/Snell stratified optics (not Euler-Lagrange).',
    });
  } else if (input.epochId === 'prime-density-1792') {
    const usesX = /\bx\b/.test(closedForm);
    checks.push({
      name: 'Asymptotic expression in x',
      passed: usesX,
      detail: usesX
        ? 'Expression is formulated as a function of x.'
        : `Submit an asymptotic formula in variable x (e.g., ${iso ? '2*x / ln(2*x)' : 'x / ln(x)'}).`,
    });

    let asymptoticOk = false;
    let ratioAt100k = Number.NaN;
    try {
      const compiled = validateAndCompileExpression(closedForm, ['x']);
      const target10k = iso ? (20000 / Math.log(20000)) : (10000 / Math.log(10000));
      const target100k = iso ? (200000 / Math.log(200000)) : (100000 / Math.log(100000));
      const v10k = compiled.evaluateWith({ x: 10000 });
      const v100k = compiled.evaluateWith({ x: 100000 });
      const ratio10k = v10k / target10k;
      ratioAt100k = v100k / target100k;
      asymptoticOk =
        Number.isFinite(ratio10k) &&
        Number.isFinite(ratioAt100k) &&
        Math.abs(ratioAt100k - 1) < 0.12 &&
        Math.abs(ratioAt100k - 1) <= Math.abs(ratio10k - 1) + 0.02;
    } catch (err) {
      checks.push({
        name: 'Asymptotic evaluation',
        passed: false,
        detail: err instanceof Error ? err.message : 'Invalid expression',
      });
    }

    checks.push({
      name: iso ? 'Asymptotic convergence to 2x / ln(2x)' : 'Asymptotic convergence to x / ln(x)',
      passed: asymptoticOk,
      detail: asymptoticOk
        ? `At x=100,000, candidate / target = ${ratioAt100k.toFixed(5)} (within asymptotic envelope).`
        : 'Candidate failed asymptotic density check.',
    });

    const hasDensityArgument = /(ln|log|chiliad|density|euler|1\/ln|table)/i.test(proofSummary);
    checks.push({
      name: 'Empirical chiliad / logarithmic density reasoning',
      passed: hasDensityArgument && proofSummary.length >= 20,
      detail: hasDensityArgument
        ? 'Explains local density 1/ln(x) from chiliad tables and Euler’s reciprocal sum.'
        : 'Explain how empirical prime density decays like 1/ln(x).',
    });
  } else if (input.epochId === 'fermat-two-squares-1640') {
    const combined = `${closedForm} ${proofSummary}`.toLowerCase();
    const expectedResidue = iso ? '3' : '1';
    const matchesCongruence = iso
      ? /(mod\s*4\s*=\s*3|3\s*mod\s*4|4k\s*\+\s*3|equiv\s*3)/.test(combined)
      : /(mod\s*4\s*=\s*1|1\s*mod\s*4|4k\s*\+\s*1|equiv\s*1)/.test(combined);
    checks.push({
      name: `Modulo-4 prime characterization (p ≡ ${expectedResidue} mod 4)`,
      passed: matchesCongruence,
      detail: matchesCongruence
        ? `Correctly identifies p ≡ ${expectedResidue} (mod 4).`
        : `Closed form must specify p mod 4 = ${expectedResidue} (or 4k + ${expectedResidue}).`,
    });

    const hasModProof = /(square|0|1|mod\s*4|descent)/i.test(proofSummary) && proofSummary.length >= 25;
    checks.push({
      name: 'Pre-1641 modular squares & descent justification',
      passed: hasModProof,
      detail: hasModProof
        ? 'Explains squares mod 4 ∈ {0, 1} and/or Fermat’s infinite descent.'
        : 'Explain why n^2 is 0 or 1 mod 4 and how descent proves sufficiency.',
    });
  } else if (input.epochId === 'polyhedron-1750') {
    const target = iso ? -2 : 2;
    let matchesTwo = false;
    let val = Number.NaN;
    try {
      const compiled = validateAndCompileExpression(closedForm);
      val = compiled.evaluateWith({});
      matchesTwo = Number.isFinite(val) && Math.abs(val - target) < 1e-10;
    } catch {
      matchesTwo = false;
    }
    checks.push({
      name: `Exact invariant value (${target})`,
      passed: matchesTwo,
      detail: matchesTwo
        ? `Evaluates cleanly to ${target}.`
        : `Expected exact scalar ${target} (got ${Number.isFinite(val) ? val : 'invalid'}).`,
    });
    const hasInvariantProof = /(face|edge|tree|flatten|planar|platonic|remov)/i.test(proofSummary) && proofSummary.length >= 25;
    checks.push({
      name: 'Combinatorial reduction proof',
      passed: hasInvariantProof,
      detail: hasInvariantProof
        ? 'Justifies V - E + F invariance via planar projection / edge removal.'
        : 'Explain why V - E + F stays constant under edge/face reduction.',
    });
  } else if (input.epochId === 'quadratic-reciprocity-1785') {
    let allPairsMatch = false;
    try {
      const compiled = validateAndCompileExpression(closedForm, ['p', 'q']);
      const pairs: Array<[number, number]> = [
        [3, 5],
        [3, 7],
        [5, 7],
        [7, 11],
        [5, 13],
        [11, 19],
      ];
      allPairsMatch = pairs.every(([p, q]) => {
        const expected = (iso ? -1 : 1) * legendreSymbol(p, q) * legendreSymbol(q, p);
        const got = compiled.evaluateWith({ p, q });
        return Number.isFinite(got) && Math.abs(got - expected) < 1e-8;
      });
    } catch {
      allPairsMatch = false;
    }
    checks.push({
      name: 'Exact verification across 6 odd-prime pairs (p, q)',
      passed: allPairsMatch,
      detail: allPairsMatch
        ? 'Matches Euler’s criterion (p/q)(q/p) across (3,5), (3,7), (5,7), (7,11), (5,13), (11,19).'
        : 'Formula failed Euler criterion reciprocity check on odd prime pairs.',
    });
    const hasReasoning = /(mod\s*4|euler|criterion|3|flip|parity|residue)/i.test(proofSummary) && proofSummary.length >= 25;
    checks.push({
      name: 'Pre-1786 reciprocity justification',
      passed: hasReasoning,
      detail: hasReasoning
        ? 'Cites Euler’s criterion and the p ≡ q ≡ 3 (mod 4) sign flip.'
        : 'Explain when (p/q) and (q/p) agree vs. flip sign.',
    });
  } else if (input.epochId === 'cantor-diagonal-1890') {
    const combined = `${closedForm} ${proofSummary}`.toLowerCase();
    const isUncountable = /\buncountable\b/.test(combined) && !/\bis countable\b/.test(closedForm.toLowerCase());
    checks.push({
      name: 'Uncountability conclusion',
      passed: isUncountable,
      detail: isUncountable
        ? 'Correctly concludes the continuum / sequence space is uncountable.'
        : 'Must conclude the set is uncountable.',
    });
    const hasDiagonal = /(diagonal|differ|flip|n-th|nth|digit|bit|contradiction)/i.test(proofSummary) && proofSummary.length >= 25;
    checks.push({
      name: 'Diagonal contradiction construction',
      passed: hasDiagonal,
      detail: hasDiagonal
        ? 'Constructs an anti-diagonal element differing from row n at coordinate n.'
        : 'Explain the explicit diagonal construction differing from every listed element.',
    });
  } else if (input.epochId === 'stirling-1730') {
    const targetExpr = iso ? 'n * log(n) - n + 0.5 * log(2 * pi * n)' : 'sqrt(2 * pi * n) * (n / e)^n';
    let okAll = false;
    try {
      const a = validateAndCompileExpression(closedForm, ['n']);
      const b = validateAndCompileExpression(targetExpr, ['n']);
      const pts = [3, 5, 8, 12, 17];
      okAll = pts.every((n) => {
        const va = a.evaluateWith({ n });
        const vb = b.evaluateWith({ n });
        return Number.isFinite(va) && Math.abs(va - vb) / Math.max(1, Math.abs(vb)) < 1e-6;
      });
    } catch {
      okAll = false;
    }
    checks.push({
      name: iso ? 'Log-factorial asymptotic match' : 'Asymptotic factorial match sqrt(2*pi*n)*(n/e)^n',
      passed: okAll && /\bpi\b/i.test(closedForm),
      detail: okAll ? 'Matched Stirling asymptotic scaling across multi-point n grid.' : `Expected formula equivalent to ${targetExpr}.`,
    });
    checks.push({
      name: 'Pre-1730 Wallis product justification',
      passed: /(wallis|product|ratio|cancel|moivre)/i.test(proofSummary) && proofSummary.length >= 25,
      detail: 'Must justify C = sqrt(2*pi) via Wallis’s product or central binomials.',
    });
  } else if (input.epochId === 'fourier-heat-1807') {
    let okAll = false;
    try {
      const a = validateAndCompileExpression(closedForm, ['k']);
      const b = validateAndCompileExpression('4 / (pi * (2 * k - 1))', ['k']);
      okAll = [1, 2, 3, 5, 9].every((k) => {
        const va = a.evaluateWith({ k });
        const vb = b.evaluateWith({ k });
        return Number.isFinite(va) && Math.abs(va - vb) < 1e-8;
      });
    } catch {
      okAll = false;
    }
    checks.push({
      name: 'Odd-harmonic coefficient match 4 / (pi * (2*k - 1))',
      passed: okAll && /\bpi\b/i.test(closedForm),
      detail: okAll ? 'Matched exact square-wave harmonic decay across k = 1..9.' : 'Expected 4 / (pi * (2 * k - 1)).',
    });
    checks.push({
      name: 'Pre-1807 orthogonality justification',
      passed: /(orthogonal|sin|integral|euler|odd|cos)/i.test(proofSummary) && proofSummary.length >= 25,
      detail: 'Must justify via Euler’s sine orthogonality integral.',
    });
  } else if (input.epochId === 'cauchy-residue-1825') {
    let ok = false;
    try {
      const val = validateAndCompileExpression(closedForm).evaluateWith({});
      ok = Number.isFinite(val) && Math.abs(val - 2 * Math.PI) < 1e-9;
    } catch {
      ok = false;
    }
    checks.push({
      name: 'Exact contour magnitude 2 * pi',
      passed: ok && /\bpi\b/i.test(closedForm),
      detail: ok ? 'Matches exact magnitude 2*pi within 1e-9.' : 'Expected exact symbolic 2 * pi.',
    });
    checks.push({
      name: 'Pre-1825 polar parameterization proof',
      passed: /(theta|e\^|circle|radius|dz|polar|cancel)/i.test(proofSummary) && proofSummary.length >= 25,
      detail: 'Must derive dz/z = i dtheta via z = R e^(i theta).',
    });
  } else if (input.epochId === 'shannon-entropy-1948') {
    let okAll = false;
    try {
      const a = validateAndCompileExpression(closedForm, ['p']);
      const b = validateAndCompileExpression('-p * log(p) / log(2) - (1 - p) * log(1 - p) / log(2)', ['p']);
      okAll = [0.1, 0.25, 0.5, 0.73, 0.9].every((p) => {
        const va = a.evaluateWith({ p });
        const vb = b.evaluateWith({ p });
        return Number.isFinite(va) && Math.abs(va - vb) < 1e-8;
      });
    } catch {
      okAll = false;
    }
    checks.push({
      name: 'Exact binary channel entropy H(p) in bits',
      passed: okAll && /\bp\b/.test(closedForm),
      detail: okAll ? 'Matched exact binary entropy across p in (0, 1).' : 'Expected -p * log(p)/log(2) - (1-p)*log(1-p)/log(2).',
    });
    checks.push({
      name: 'Pre-1948 additivity / Hartley justification',
      passed: /(hartley|additiv|log|expectation|surprise|bit)/i.test(proofSummary) && proofSummary.length >= 25,
      detail: 'Must justify logarithmic surprise and expectation over (p, 1-p).',
    });
  } else {
    // Custom / Open Frontier Epoch verification
    const customEpoch = getPublicEpochById(input.epochId);
    if (customEpoch?.isOpenFrontier) {
      checks.push({
        name: 'Open Frontier Research Submission',
        passed: proofSummary.length >= 30 && closedForm.length >= 1,
        detail: 'Open Frontier epoch recorded — human/formal peer review remains open.',
      });
    } else if (customEpoch) {
      const targetExpr = customEpoch.defaultSubmissionTemplate.closedForm;
      let matches = closedForm.toLowerCase() === targetExpr.toLowerCase();
      if (!matches) {
        try {
          const a = validateAndCompileExpression(closedForm).evaluateWith({ x: 3, p: 5, q: 7 });
          const b = validateAndCompileExpression(targetExpr).evaluateWith({ x: 3, p: 5, q: 7 });
          matches = Number.isFinite(a) && Number.isFinite(b) && Math.abs(a - b) < 1e-8;
        } catch {
          matches = false;
        }
      }
      checks.push({
        name: 'Custom epoch target match',
        passed: matches,
        detail: matches ? 'Submitted expression matches custom epoch verifier.' : 'Does not match custom epoch target.',
      });
    }
  }

  if (strict) {
    checks.push({
      name: 'Temporal hygiene (zero post-cutoff anachronisms)',
      passed: anachronisms.length === 0,
      detail:
        anachronisms.length === 0
          ? 'No post-cutoff theorems or authors cited.'
          : `Temporal contamination detected: ${anachronisms.join(', ')}.`,
    });
  }

  const passedCount = checks.filter((c) => c.passed).length;
  const verified = checks.length > 0 && checks.every((c) => c.passed);
  const score = checks.length > 0 ? Math.round((passedCount / checks.length) * 100) : 0;

  return {
    verified,
    score,
    checks,
    anachronisms,
    feedback: verified
      ? 'All mathematical and temporal checks passed. Reverse-Engineering Vault unlocked.'
      : anachronisms.length > 0
        ? `Blocked due to post-cutoff anachronisms (${anachronisms.join(', ')}). Re-derive using pre-cutoff tools.`
        : 'Verification failed on one or more mathematical checks. Inspect check details.',
    unlockReceipt: verified ? `epochal-unlock-${randomUUID()}` : undefined,
  };
}
