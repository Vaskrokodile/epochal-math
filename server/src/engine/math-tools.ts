import {
  all,
  create,
  derivative as mathDerivative,
  parse,
  simplify as mathSimplify,
  type MathNode,
} from 'mathjs';

const math = create(all, {});

const ALLOWED_FUNCTIONS = new Set([
  'sin',
  'cos',
  'tan',
  'asin',
  'acos',
  'atan',
  'sinh',
  'cosh',
  'tanh',
  'sqrt',
  'cbrt',
  'exp',
  'log',
  'ln',
  'abs',
  'pow',
  'floor',
  'ceil',
  'min',
  'max',
]);

const ALLOWED_CONSTANTS = new Set(['pi', 'e', 'tau', 'phi']);
const ALLOWED_VARIABLES = new Set(['x', 'y', 't', 'n', 'k', 'r', 'p', 'q', 'R', 'C', 'g', 'a']);
const ALLOWED_OPERATORS = new Set([
  'add',
  'subtract',
  'multiply',
  'divide',
  'pow',
  'unaryMinus',
  'unaryPlus',
]);

export function validateAndCompileExpression(
  expression: string,
  extraAllowedVars: string[] = [],
): {
  node: MathNode;
  evaluateWith: (scope: Record<string, number>) => number;
} {
  const trimmed = expression.trim();
  if (!trimmed || trimmed.length > 400) {
    throw new Error('Expression must be between 1 and 400 characters.');
  }

  // Normalize common math notation like ln(...) -> log(...) for mathjs
  const normalized = trimmed.replace(/\bln\s*\(/g, 'log(');
  const ast = parse(normalized);
  const allowedVars = new Set([...ALLOWED_VARIABLES, ...extraAllowedVars]);

  ast.traverse((node: MathNode, _path: string, parent: MathNode | null) => {
    const type = node.type;
    if (
      type === 'ConstantNode' ||
      type === 'ParenthesisNode'
    ) {
      return;
    }

    if (type === 'OperatorNode') {
      const opNode = node as unknown as { fn: string };
      if (!ALLOWED_OPERATORS.has(opNode.fn)) {
        throw new Error(`Disallowed operator: ${opNode.fn}`);
      }
      return;
    }

    if (type === 'SymbolNode') {
      const symNode = node as unknown as { name: string };
      const isFunctionCallTarget =
        parent !== null &&
        parent.type === 'FunctionNode' &&
        (parent as unknown as { fn?: MathNode }).fn === node;

      if (isFunctionCallTarget) {
        if (!ALLOWED_FUNCTIONS.has(symNode.name)) {
          throw new Error(`Disallowed function: ${symNode.name}`);
        }
        return;
      }

      if (!ALLOWED_CONSTANTS.has(symNode.name) && !allowedVars.has(symNode.name)) {
        throw new Error(`Disallowed symbol: ${symNode.name}`);
      }
      return;
    }

    if (type === 'FunctionNode') {
      const fnNode = node as unknown as { fn: MathNode };
      if (fnNode.fn.type !== 'SymbolNode') {
        throw new Error('Indirect function invocation is disallowed.');
      }
      return;
    }

    throw new Error(`Disallowed AST node type: ${type}`);
  });

  const compiled = ast.compile();

  return {
    node: ast,
    evaluateWith(scope: Record<string, number>): number {
      const val = compiled.evaluate(scope);
      if (typeof val === 'number') return val;
      if (val && typeof val === 'object' && 're' in val && 'im' in val) {
        const complex = val as { re: number; im: number };
        if (Math.abs(complex.im) < 1e-9) return complex.re;
        return Number.NaN;
      }
      throw new Error('Expression did not evaluate to a real scalar.');
    },
  };
}

export interface SymbolicComputeInput {
  expression: string;
  operation: 'evaluate' | 'simplify' | 'derivative' | 'series' | 'roots';
  variable?: string;
  point?: number;
  order?: number;
}

export function runSymbolicCompute(input: SymbolicComputeInput): Record<string, unknown> {
  const variable = input.variable ?? 'x';
  const point = input.point ?? 0;
  const order = Math.max(1, Math.min(8, input.order ?? 4));
  const { node, evaluateWith } = validateAndCompileExpression(input.expression, [variable]);

  if (input.operation === 'evaluate') {
    const value = evaluateWith({ [variable]: point });
    return {
      operation: 'evaluate',
      expression: input.expression,
      variable,
      point,
      value,
    };
  }

  if (input.operation === 'simplify') {
    const simplified = mathSimplify(node);
    return {
      operation: 'simplify',
      expression: input.expression,
      simplified: simplified.toString(),
    };
  }

  if (input.operation === 'derivative') {
    const deriv = mathDerivative(node, variable);
    const simplified = mathSimplify(deriv);
    let valueAtPoint: number | null = null;
    try {
      const compiled = validateAndCompileExpression(simplified.toString(), [variable]);
      valueAtPoint = compiled.evaluateWith({ [variable]: point });
    } catch {
      valueAtPoint = null;
    }
    return {
      operation: 'derivative',
      expression: input.expression,
      variable,
      derivative: simplified.toString(),
      point,
      valueAtPoint,
    };
  }

  if (input.operation === 'series') {
    const coefficients: Array<{ power: number; coefficient: number; term: string }> = [];
    let current: MathNode = node;
    let factorial = 1;
    for (let k = 0; k <= order; k++) {
      if (k > 0) factorial *= k;
      const compiled = validateAndCompileExpression(current.toString(), [variable]);
      const val = compiled.evaluateWith({ [variable]: point });
      const coeff = val / factorial;
      if (Number.isFinite(coeff) && Math.abs(coeff) > 1e-12) {
        const rounded = Number(coeff.toPrecision(10));
        coefficients.push({
          power: k,
          coefficient: rounded,
          term: k === 0 ? `${rounded}` : `${rounded}*(${variable}${point === 0 ? '' : `-${point}`})^${k}`,
        });
      }
      if (k < order) {
        current = mathSimplify(mathDerivative(current, variable));
      }
    }
    return {
      operation: 'series',
      expression: input.expression,
      variable,
      center: point,
      order,
      coefficients,
      expansion: coefficients.map((c) => c.term).join(' + ') || '0',
    };
  }

  // roots: bracket & refine real roots on [-20, 20]
  const roots: number[] = [];
  const step = 0.25;
  let prevX = -20;
  let prevY = evaluateWith({ [variable]: prevX });
  for (let x = -20 + step; x <= 20; x += step) {
    const y = evaluateWith({ [variable]: x });
    if (Number.isFinite(prevY) && Number.isFinite(y) && prevY * y <= 0) {
      let lo = prevX;
      let hi = x;
      let fLo = prevY;
      for (let iter = 0; iter < 48; iter++) {
        const mid = 0.5 * (lo + hi);
        const fMid = evaluateWith({ [variable]: mid });
        if (Math.abs(fMid) < 1e-12) {
          lo = mid;
          hi = mid;
          break;
        }
        if (fLo * fMid <= 0) {
          hi = mid;
        } else {
          lo = mid;
          fLo = fMid;
        }
      }
      const root = Number((0.5 * (lo + hi)).toPrecision(10));
      if (!roots.some((r) => Math.abs(r - root) < 1e-5)) {
        roots.push(root);
      }
    }
    prevX = x;
    prevY = y;
  }

  return {
    operation: 'roots',
    expression: input.expression,
    variable,
    interval: [-20, 20],
    roots,
  };
}

export type NumericalExperimentSpec =
  | {
      kind: 'partial_sum';
      termExpression?: string;
      nValues?: number[];
    }
  | {
      kind: 'cubic_test';
      candidateExpression: string;
      cases?: Array<{ p: number; q: number }>;
    }
  | {
      kind: 'graph_parity';
      edges?: Array<[string, string]>;
    }
  | {
      kind: 'integral_quadrature';
      integrandExpression?: string;
      limit?: number;
      subdivisions?: number;
    }
  | {
      kind: 'brachistochrone_time';
      endX?: number;
      endY?: number;
    }
  | {
      kind: 'prime_chiliads';
      maxN?: number;
    };

export function runNumericalExperiment(spec: NumericalExperimentSpec): Record<string, unknown> {
  if (spec.kind === 'partial_sum') {
    const expr = spec.termExpression ?? '1 / n^2';
    const { evaluateWith } = validateAndCompileExpression(expr, ['n']);
    const targets = (spec.nValues && spec.nValues.length > 0 ? spec.nValues : [10, 100, 1000, 10000]).map((n) =>
      Math.max(1, Math.min(50000, Math.floor(n))),
    );
    const maxN = Math.max(...targets);
    const targetSet = new Set(targets);
    const results: Array<{ N: number; partialSum: number; sixTimesSum: number; ratioToPiSquared: number }> = [];
    let running = 0;
    for (let n = 1; n <= maxN; n++) {
      running += evaluateWith({ n });
      if (targetSet.has(n)) {
        results.push({
          N: n,
          partialSum: Number(running.toFixed(10)),
          sixTimesSum: Number((running * 6).toFixed(8)),
          ratioToPiSquared: Number((running / (Math.PI * Math.PI)).toFixed(10)),
        });
      }
    }
    return {
      kind: 'partial_sum',
      termExpression: expr,
      results,
      referenceConstants: {
        piSquaredOver6: Number(((Math.PI * Math.PI) / 6).toFixed(10)),
        piSquared: Number((Math.PI * Math.PI).toFixed(10)),
      },
    };
  }

  if (spec.kind === 'cubic_test') {
    const { evaluateWith } = validateAndCompileExpression(spec.candidateExpression, ['p', 'q']);
    const cases = spec.cases && spec.cases.length > 0 ? spec.cases.slice(0, 8) : [
      { p: 3, q: 2 },
      { p: 6, q: 20 },
      { p: 9, q: 26 },
      { p: 12, q: 16 },
    ];
    const evaluations = cases.map(({ p, q }) => {
      const x = evaluateWith({ p, q });
      const residual = x * x * x + p * x - q;
      return {
        p,
        q,
        x: Number(x.toPrecision(10)),
        residual: Number(Math.abs(residual).toExponential(3)),
        satisfied: Math.abs(residual) < 1e-8,
      };
    });
    return {
      kind: 'cubic_test',
      candidateExpression: spec.candidateExpression,
      evaluations,
      allSatisfied: evaluations.every((e) => e.satisfied),
    };
  }

  if (spec.kind === 'graph_parity') {
    const edges: Array<[string, string]> =
      spec.edges && spec.edges.length > 0
        ? spec.edges.slice(0, 50)
        : [
            ['A', 'B'],
            ['A', 'B'],
            ['A', 'C'],
            ['A', 'C'],
            ['A', 'D'],
            ['B', 'D'],
            ['C', 'D'],
          ];

    const degrees: Record<string, number> = {};
    for (const [u, v] of edges) {
      degrees[u] = (degrees[u] ?? 0) + 1;
      degrees[v] = (degrees[v] ?? 0) + 1;
    }
    const oddVertices = Object.entries(degrees)
      .filter(([, deg]) => deg % 2 === 1)
      .map(([v]) => v);

    return {
      kind: 'graph_parity',
      edgeCount: edges.length,
      degrees,
      oddVertices,
      oddVertexCount: oddVertices.length,
      walkPossible: oddVertices.length === 0 || oddVertices.length === 2,
      closedTourPossible: oddVertices.length === 0,
    };
  }

  if (spec.kind === 'integral_quadrature') {
    const expr = spec.integrandExpression ?? 'exp(-x^2)';
    const { evaluateWith } = validateAndCompileExpression(expr, ['x']);
    const limit = Math.max(1, Math.min(20, spec.limit ?? 8));
    let n = Math.max(100, Math.min(4000, spec.subdivisions ?? 1000));
    if (n % 2 === 1) n += 1;

    const a = -limit;
    const b = limit;
    const h = (b - a) / n;
    let sum = evaluateWith({ x: a }) + evaluateWith({ x: b });
    for (let i = 1; i < n; i++) {
      const x = a + i * h;
      sum += (i % 2 === 0 ? 2 : 4) * evaluateWith({ x });
    }
    const integral = (h / 3) * sum;
    return {
      kind: 'integral_quadrature',
      integrandExpression: expr,
      interval: [a, b],
      subdivisions: n,
      integralEstimate: Number(integral.toFixed(10)),
      integralSquared: Number((integral * integral).toFixed(10)),
      pi: Number(Math.PI.toFixed(10)),
      sqrtPi: Number(Math.sqrt(Math.PI).toFixed(10)),
    };
  }

  if (spec.kind === 'brachistochrone_time') {
    // Compare descent time from (0, 0) to (endX, endY) under g = 9.81
    // Default (pi, 2) matches cycloid with R=1 at theta=pi: x = pi, y = 2
    const endX = spec.endX ?? Math.PI;
    const endY = spec.endY ?? 2;
    const g = 9.81;
    const steps = 1000;

    // 1. Straight line: y(x) = (endY / endX) * x
    const slope = endY / endX;
    let tLine = 0;
    const dx = endX / steps;
    for (let i = 0; i < steps; i++) {
      const xMid = (i + 0.5) * dx;
      const yMid = Math.max(1e-7, slope * xMid);
      tLine += (Math.sqrt(1 + slope * slope) / Math.sqrt(2 * g * yMid)) * dx;
    }

    // 2. Quadratic parabola: y(x) = endY * (x / endX)^2
    let tParabola = 0;
    for (let i = 0; i < steps; i++) {
      const xMid = (i + 0.5) * dx;
      const yMid = Math.max(1e-7, endY * (xMid / endX) ** 2);
      const yp = (2 * endY * xMid) / (endX * endX);
      tParabola += (Math.sqrt(1 + yp * yp) / Math.sqrt(2 * g * yMid)) * dx;
    }

    // 3. Inverted cycloid solved for (endX, endY) via bisection on theta_1 in (0, 2*pi)
    let lo = 0.05;
    let hi = Math.PI * 1.95;
    const targetRatio = endX / endY;
    for (let iter = 0; iter < 60; iter++) {
      const mid = 0.5 * (lo + hi);
      const ratio = (mid - Math.sin(mid)) / (1 - Math.cos(mid));
      if (ratio < targetRatio) lo = mid;
      else hi = mid;
    }
    const thetaEnd = 0.5 * (lo + hi);
    const R = endY / (1 - Math.cos(thetaEnd));
    // Exact analytical time along cycloid: T = sqrt(R / g) * thetaEnd
    const tCycloid = Math.sqrt(R / g) * thetaEnd;

    // 4. Circular arc connecting (0,0) and (endX, endY) with horizontal tangent at bottom if possible
    const rCircle = (endX * endX + endY * endY) / (2 * endY);
    let tCircle = 0;
    const dTheta = Math.asin(Math.min(1, endX / rCircle)) / steps;
    const thetaMax = Math.asin(Math.min(1, endX / rCircle));
    for (let i = 0; i < steps; i++) {
      const phi = (i + 0.5) * dTheta;
      const yVal = Math.max(1e-7, rCircle * (1 - Math.cos(phi)));
      // Use complementary angle from top: wait—let's integrate from bottom-like arc shifted to (0,0):
      const phiFromTop = thetaMax - (i + 0.5) * dTheta;
      const yDrop = Math.max(1e-7, rCircle * (Math.cos(phiFromTop) - Math.cos(thetaMax)));
      void yVal;
      tCircle += ((rCircle * dTheta) / Math.sqrt(2 * g * yDrop));
    }

    return {
      kind: 'brachistochrone_time',
      endpoint: { x: endX, y: endY },
      descentTimesSeconds: {
        straightLine: Number(tLine.toFixed(6)),
        parabola: Number(tParabola.toFixed(6)),
        circularArc: Number(tCircle.toFixed(6)),
        cycloid: Number(tCycloid.toFixed(6)),
      },
      fastestCurve: 'cycloid',
      cycloidRadiusR: Number(R.toFixed(6)),
      snellInvariantConstant: Number((2 * R).toFixed(6)),
    };
  }

  // prime_chiliads
  const maxN = Math.max(1000, Math.min(200000, Math.floor(spec.maxN ?? 100000)));
  const isComposite = new Uint8Array(maxN + 1);
  for (let i = 2; i * i <= maxN; i++) {
    if (!isComposite[i]) {
      for (let j = i * i; j <= maxN; j += i) {
        isComposite[j] = 1;
      }
    }
  }

  const checkpoints = [1000, 5000, 10000, 25000, 50000, 100000].filter((c) => c <= maxN);
  if (!checkpoints.includes(maxN)) checkpoints.push(maxN);
  const checkpointSet = new Set(checkpoints);

  const table: Array<{
    x: number;
    piX: number;
    xOverPi: number;
    lnX: number;
    xOverLnX: number;
    ratioPiToModel: number;
  }> = [];

  let primeCount = 0;
  for (let n = 2; n <= maxN; n++) {
    if (!isComposite[n]) primeCount++;
    if (checkpointSet.has(n)) {
      const xOverLn = n / Math.log(n);
      table.push({
        x: n,
        piX: primeCount,
        xOverPi: Number((n / primeCount).toFixed(4)),
        lnX: Number(Math.log(n).toFixed(4)),
        xOverLnX: Number(xOverLn.toFixed(2)),
        ratioPiToModel: Number((primeCount / xOverLn).toFixed(5)),
      });
    }
  }

  return {
    kind: 'prime_chiliads',
    maxN,
    table,
  };
}
