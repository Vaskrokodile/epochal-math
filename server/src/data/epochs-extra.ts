import type { EpochPublicDefinition, PostCutoffSentinel } from './epochs-public.js';
import type { IsomorphVariant } from '../../../shared/types.js';

export const CORE_EPOCH_ISOMORPHS: Record<string, IsomorphVariant> = {
  'basel-1734': {
    title: 'Anonymized 1734 Odd-Square Reciprocal Series (Iso-Morph)',
    equationLatex: '\\sum_{k=0}^{\\infty} \\frac{1}{(2k+1)^2} = 1 + \\frac{1}{9} + \\frac{1}{25} + \\frac{1}{49} + \\cdots = \\; ?',
    problemStatement:
      'Anti-memorization isomorphic twin: Determine the exact closed form of the sum of reciprocals of ODD squares (1 + 1/9 + 1/25 + ...) using strictly pre-1735 tools.',
    verifierHint: 'Submit exact closedForm (e.g., pi^2 / 8) and justify via sin/cos roots or separating even/odd terms.',
    defaultSubmissionTemplate: {
      closedForm: 'pi^2 / 8',
      proofSummary:
        'Using cos(x) = 1 - x^2/2 + ... with roots at ±(2k+1)*pi/2 (or splitting S = S_odd + S_even where S_even = S/4 and S = pi^2/6 from sin(x)/x), we obtain S_odd = (3/4)*(pi^2/6) = pi^2 / 8.',
    },
  },
  'depressed-cubic-1535': {
    title: 'Scaled Venetian Cubic Disputation (Iso-Morph)',
    equationLatex: 'x^3 + 3 p x = 2 q \\qquad (p > 0, \\; q > 0)',
    problemStatement:
      'Anti-memorization isomorphic twin: Find the general algebraic radical formula in p and q solving the scaled depressed cubic x^3 + 3px = 2q.',
    verifierHint: 'Submit closedForm in p and q (e.g., cbrt(q + sqrt(q^2 + p^3)) + cbrt(q - sqrt(q^2 + p^3))).',
    defaultSubmissionTemplate: {
      closedForm: 'cbrt(q + sqrt(q^2 + p^3)) + cbrt(q - sqrt(q^2 + p^3))',
      proofSummary:
        'Split x = u - v so (u - v)^3 + 3uv(u - v) = u^3 - v^3. Imposing uv = p removes the 3px term, giving u^3 - v^3 = 2q and u^3*v^3 = p^3, a quadratic in u^3.',
    },
  },
  'konigsberg-1735': {
    title: 'Five-District River Crossing Variant (Iso-Morph)',
    equationLatex: '\\deg(A)=4,\\; \\deg(B)=4,\\; \\deg(C)=3,\\; \\deg(D)=3,\\; \\deg(E)=2 \\implies \\text{Walk} = \\; ?',
    problemStatement:
      'Anti-memorization isomorphic twin: A sister river city has 5 districts with degrees (4, 4, 3, 3, 2) connected by 8 bridges. Determine whether a single-crossing walk exists and state the general parity law.',
    verifierHint: 'Submit closedForm stating "possible; odd_degrees <= 2" (since exactly 2 districts have odd degree).',
    defaultSubmissionTemplate: {
      closedForm: 'possible; odd_degrees <= 2',
      proofSummary:
        'Every intermediate district requires even degree (pairs of entry and exit bridges), while up to 2 odd-degree endpoints are permitted. Here only C (3) and D (3) are odd (2 odd vertices), so a single-crossing walk is possible starting at C and ending at D.',
    },
  },
  'gaussian-integral-1778': {
    title: 'Scaled Exponential Bell Integral (Iso-Morph)',
    equationLatex: 'J = \\int_{-\\infty}^{\\infty} e^{-4 x^2}\\,dx = \\; ?',
    problemStatement:
      'Anti-memorization isomorphic twin: Evaluate the exact closed-form integral of exp(-4*x^2) over (-infinity, +infinity) using pre-1779 calculus.',
    verifierHint: 'Submit exact closedForm (e.g., sqrt(pi) / 2) and explain scaling u = 2x + 2D polar squaring.',
    defaultSubmissionTemplate: {
      closedForm: 'sqrt(pi) / 2',
      proofSummary:
        'Substitute u = 2x (dx = du/2) so J = (1/2) * int e^{-u^2} du. Squaring into R^2 and switching to polar coordinates dx dy = r dr dtheta gives I^2 = pi, hence J = sqrt(pi) / 2.',
    },
  },
  'brachistochrone-1696': {
    title: 'Stratified Gravity Least-Time Trajectory (Iso-Morph)',
    equationLatex: 'T[y] = \\int \\frac{\\sqrt{1 + (y\')^2}}{\\sqrt{y}}\\,dx \\longrightarrow \\min',
    problemStatement:
      'Anti-memorization isomorphic twin: Determine the optimal curve minimizing the dimensionless least-time functional int sqrt(1+(y\')^2)/sqrt(y) dx using Fermat/Snell optics.',
    verifierHint: 'Submit closedForm identifying "cycloid" and the Snell invariant y*(1+(y\')^2)=C.',
    defaultSubmissionTemplate: {
      closedForm: 'cycloid; y * (1 + (y\')^2) = C',
      proofSummary:
        'By Fermat least time and Snell refraction law across stratified layers with speed proportional to sqrt(y), sin(alpha)/sqrt(y) = constant yields y*(1+(y\')^2)=C, an inverted cycloid.',
    },
  },
  'prime-density-1792': {
    title: 'Even-Interval Prime Count Scaling (Iso-Morph)',
    equationLatex: '\\pi(2x) = \\#\\{p \\le 2x : p \\text{ prime}\\} \\sim \\; ?',
    problemStatement:
      'Anti-memorization isomorphic twin: Determine the asymptotic formula for the number of primes up to 2x as x grows large.',
    verifierHint: 'Submit closedForm in x (e.g., 2*x / ln(2*x)) justified via chiliad prime density 1/ln(t).',
    defaultSubmissionTemplate: {
      closedForm: '2 * x / ln(2 * x)',
      proofSummary:
        'Since empirical chiliad tables and Euler reciprocal sum show local prime density near t is 1/ln(t), the prime count up to 2x scales asymptotically as 2*x / ln(2*x).',
    },
  },
};

export const EXTRA_EPOCHS_PUBLIC: Omit<EpochPublicDefinition, 'peers' | 'eraCapabilities'>[] = [
  {
    id: 'fermat-two-squares-1640',
    slug: 'fermat-two-squares-1640',
    title: 'Fermat’s Sum of Two Squares',
    year: 1640,
    cutoffDate: '1640-12-24',
    location: 'Toulouse & Paris (Mersenne Circle)',
    mathematicianContext: 'Albert Girard (1625), Marin Mersenne, Pierre de Fermat',
    difficulty: 'Classical',
    equationLatex: 'p = a^2 + b^2 \\quad (p \\text{ odd prime}) \\iff p \\equiv \\; ? \\pmod 4',
    problemStatement:
      'Determine the exact congruence condition modulo 4 characterizing which odd primes p can be written as a sum of two integer squares a^2 + b^2.',
    historicalSetting:
      'On Christmas Eve 1640, Pierre de Fermat corresponded with Marin Mersenne about Diophantus’s Arithmetica: 5 = 1^2+2^2, 13 = 2^2+3^2, 17 = 1^2+4^2, whereas 3, 7, 11, 19 resist every decomposition into two squares.',
    knownConstraints: [
      'Pre-1641 arithmetic: Every integer square n^2 is congruent to 0 or 1 modulo 4.',
      'Pre-1641 identity (Brahmagupta-Fibonacci): (a^2 + b^2)(c^2 + d^2) = (ac - bd)^2 + (ad + bc)^2.',
      'Forbidden post-cutoff concepts: Gaussian integers Z[i] (Gauss 1832), Minkowski geometry of numbers (1896), Zagier one-sentence involution (1990).',
    ],
    verifierHint: 'Submit closedForm "p mod 4 = 1" (or "4k + 1") and justify via squares mod 4 and infinite descent.',
    defaultSubmissionTemplate: {
      closedForm: 'p mod 4 = 1',
      proofSummary:
        'Because every integer square is 0 or 1 mod 4, a sum of two squares a^2 + b^2 can only be 0, 1, or 2 mod 4 — immediately ruling out all primes p = 3 mod 4. Conversely, Fermat’s infinite descent shows every prime p = 1 mod 4 is expressible as a^2 + b^2.',
    },
    isomorph: {
      title: 'Toulouse Congruence Exclusion for Prime Norms (Iso-Morph)',
      equationLatex: 'p \\neq a^2 + b^2 \\quad (p \\text{ odd prime}) \\iff p \\equiv \\; ? \\pmod 4',
      problemStatement:
        'Anti-memorization twin: State the exact modulo-4 congruence class of odd primes that CANNOT be expressed as a sum of two squares.',
      verifierHint: 'Submit closedForm "p mod 4 = 3" justified via quadratic residues mod 4.',
      defaultSubmissionTemplate: {
        closedForm: 'p mod 4 = 3',
        proofSummary:
          'Any integer square satisfies n^2 = 0 or 1 (mod 4), so a^2 + b^2 can never equal 3 (mod 4). Hence every odd prime p = 3 mod 4 is impossible.',
      },
    },
    primarySources: [
      {
        id: 'fermat-doc-diophantus-1621',
        epochId: 'fermat-two-squares-1640',
        year: 1621,
        author: 'Claude Gaspard Bachet (Diophantus Edition)',
        title: 'Arithmetica Book III — Squares Modulo 4 Observation',
        sourceType: 'treatise',
        excerpt: 'Primes 5, 13, 17, 29, 37, 41 split into two squares; 3, 7, 11, 19, 23 never do.',
        fullText:
          'Even squares (2m)^2 = 4m^2 leave remainder 0 mod 4; odd squares (2m+1)^2 = 4m(m+1) + 1 leave remainder 1 mod 4. Adding any two squares leaves remainder 0, 1, or 2 modulo 4.',
        equationsLatex: ['n^2 \\equiv 0, 1 \\pmod 4 \\implies a^2 + b^2 \\not\\equiv 3 \\pmod 4'],
        tags: ['mod 4', 'squares', 'primes', 'diophantus'],
      },
      {
        id: 'fermat-doc-girard-1625',
        epochId: 'fermat-two-squares-1640',
        year: 1625,
        author: 'Albert Girard',
        title: 'Annotations on Stevin’s Arithmétique',
        sourceType: 'lemma',
        excerpt: 'Every prime exceeding a multiple of 4 by 1 appears to be a sum of two squares.',
        fullText:
          'Empirically checking primes: 5=1+4, 13=4+9, 17=1+16, 29=4+25, 37=1+36, 41=16+25. Furthermore, products of sums of two squares remain sums of two squares.',
        equationsLatex: ['(a^2+b^2)(c^2+d^2) = (ac-bd)^2 + (ad+bc)^2'],
        tags: ['girard', 'brahmagupta', 'conjecture'],
      },
    ],
  },
  {
    id: 'polyhedron-1750',
    slug: 'polyhedron-1750',
    title: 'Euler’s Polyhedron Formula',
    year: 1750,
    cutoffDate: '1750-11-13',
    location: 'Berlin Academy of Sciences',
    mathematicianContext: 'René Descartes (unpublished 1630 notes), Christian Goldbach, Leonhard Euler',
    difficulty: 'Foundational',
    equationLatex: 'V - E + F = \\; ? \\qquad (\\text{for every convex polyhedron})',
    problemStatement:
      'Discover the universal invariant value of V - E + F (Vertices minus Edges plus Faces) across all convex polyhedra and justify why it holds universally.',
    historicalSetting:
      'On November 14, 1750, Euler wrote to Christian Goldbach announcing he had found a universal numerical law governing the vertices (anguli solidi), edges (acies), and faces (hedra) of every convex polyhedron—astonished that Euclid and Archimedes had missed it.',
    knownConstraints: [
      'Test solids: Tetrahedron (V=4, E=6, F=4), Cube (8, 12, 6), Octahedron (6, 12, 8), Dodecahedron (20, 30, 12), Icosahedron (12, 30, 20).',
      'Combinatorial reduction: Removing an edge separating two faces reduces E by 1 and F by 1, preserving V - E + F.',
      'Forbidden post-cutoff concepts: Cauchy planar graph proof (1811), Poincaré homology (1895), Gauss-Bonnet theorem (1848).',
    ],
    verifierHint: 'Submit closedForm "2" and explain the edge-removal / face-merging invariant on convex polyhedra.',
    defaultSubmissionTemplate: {
      closedForm: '2',
      proofSummary:
        'Across all Platonic solids and prisms, V - E + F = 2. Removing one face flattens the polyhedron into a planar network; removing an edge merges two faces (keeping V - E + F invariant) until a spanning tree with V vertices, V-1 edges, and 1 outer face remains, yielding V - (V-1) + 1 = 2.',
    },
    isomorph: {
      title: 'Prismatic & Antiprismatic Dual Invariant (Iso-Morph)',
      equationLatex: 'E - V - F = \\; ? \\qquad (\\text{convex polyhedra})',
      problemStatement:
        'Anti-memorization twin: Determine the universal constant value of E - V - F across all convex polyhedra.',
      verifierHint: 'Submit closedForm "-2" justified by edge/face combinatorial reduction.',
      defaultSubmissionTemplate: {
        closedForm: '-2',
        proofSummary:
          'Because V - E + F = 2 for every convex polyhedron (by flattening and reducing edges to a spanning tree), negating gives E - V - F = -2.',
      },
    },
    primarySources: [
      {
        id: 'poly-doc-euclid-solids',
        epochId: 'polyhedron-1750',
        year: 1749,
        author: 'Berlin Academy Geometric Table',
        title: 'Counts of Vertices, Edges, and Faces for Convex Solids',
        sourceType: 'table',
        excerpt: 'Tetrahedron (4,6,4), Cube (8,12,6), Triangular Prism (6,9,5), Square Pyramid (5,8,5).',
        fullText:
          'Solid table: Tetrahedron V=4 E=6 F=4; Square Pyramid V=5 E=8 F=5; Triangular Prism V=6 E=9 F=5; Octahedron V=6 E=12 F=8; Cube V=8 E=12 F=6; Icosahedron V=12 E=30 F=20; Dodecahedron V=20 E=30 F=12.',
        equationsLatex: ['4-6+4 = 2,\\quad 8-12+6 = 2,\\quad 20-30+12 = 2'],
        tags: ['polyhedron', 'platonic', 'vertices', 'edges', 'faces'],
      },
    ],
  },
  {
    id: 'quadratic-reciprocity-1785',
    slug: 'quadratic-reciprocity-1785',
    title: 'Quadratic Reciprocity Law',
    year: 1785,
    cutoffDate: '1785-05-01',
    location: 'Paris & Berlin',
    mathematicianContext: 'Leonhard Euler (1783), Adrien-Marie Legendre (1785)',
    difficulty: 'Frontier',
    equationLatex: '\\left(\\frac{p}{q}\\right)\\left(\\frac{q}{p}\\right) = \\; ? \\qquad (p, q \\text{ distinct odd primes})',
    problemStatement:
      'Discover the exact closed-form law relating whether p is a quadratic residue modulo q to whether q is a quadratic residue modulo p for distinct odd primes p and q.',
    historicalSetting:
      'Euler empirically observed a stunning symmetry between x^2 ≡ p (mod q) and y^2 ≡ q (mod p) in 1783 without proof. By 1785, Legendre sought a compact closed-form formula predicting when the two solvability indicators agree or oppose.',
    knownConstraints: [
      'Euler’s criterion (1755): (a/p) ≡ a^((p-1)/2) (mod p) equals +1 if a is a nonzero square mod p, and -1 otherwise.',
      'Forbidden post-cutoff concepts: Gauss Disquisitiones Arithmeticae (1801), Eisenstein lattice point proof (1844), Artin reciprocity (1927).',
    ],
    verifierHint: 'Submit closedForm "(-1)^(((p-1)/2)*((q-1)/2))" and explain the p, q ≡ 3 (mod 4) sign flip.',
    defaultSubmissionTemplate: {
      closedForm: '(-1)^(((p-1)/2)*((q-1)/2))',
      proofSummary:
        'Tabulating quadratic residues via Euler’s criterion a^((p-1)/2) mod p across distinct odd primes shows (p/q) and (q/p) agree whenever at least one of p, q is 1 (mod 4), and flip sign precisely when both p and q are 3 (mod 4), captured by (-1)^(((p-1)/2)*((q-1)/2)).',
    },
    isomorph: {
      title: 'Inverted Sign-Flip Parity Exponent (Iso-Morph)',
      equationLatex: '-\\left(\\frac{p}{q}\\right)\\left(\\frac{q}{p}\\right) = \\; ?',
      problemStatement:
        'Anti-memorization twin: Express - (p/q)(q/p) as a closed-form function of distinct odd primes p and q.',
      verifierHint: 'Submit closedForm "-(-1)^(((p-1)/2)*((q-1)/2))".',
      defaultSubmissionTemplate: {
        closedForm: '-(-1)^(((p-1)/2)*((q-1)/2))',
        proofSummary:
          'Since Euler’s criterion tables show (p/q)(q/p) = (-1)^(((p-1)/2)*((q-1)/2)), multiplying by -1 gives -(-1)^(((p-1)/2)*((q-1)/2)).',
      },
    },
    primarySources: [
      {
        id: 'qr-doc-euler-1783',
        epochId: 'quadratic-reciprocity-1785',
        year: 1783,
        author: 'Leonhard Euler',
        title: 'Observationes circa divisionem quadratorum per numeros primos',
        sourceType: 'treatise',
        excerpt: 'Euler’s criterion (a/p) ≡ a^((p-1)/2) mod p reveals symmetry across odd primes.',
        fullText:
          'Checking pairs (p,q): for (3,5), 3 is non-square mod 5 (-1) and 5≡2 is non-square mod 3 (-1), product +1. For (3,7), 3 is non-square mod 7 (-1), while 7≡1 is square mod 3 (+1), product -1! Notice both 3 and 7 are 3 mod 4.',
        equationsLatex: ['\\left(\\frac{a}{p}\\right) \\equiv a^{(p-1)/2} \\pmod p'],
        tags: ['euler', 'quadratic residue', 'primes', 'mod 4'],
      },
    ],
  },
  {
    id: 'cantor-diagonal-1890',
    slug: 'cantor-diagonal-1890',
    title: 'Uncountability of the Real Continuum',
    year: 1890,
    cutoffDate: '1890-12-01',
    location: 'University of Halle',
    mathematicianContext: 'Georg Cantor (1874 interval proof, preparing the 1891 diagonal argument), Richard Dedekind',
    difficulty: 'Classical',
    equationLatex: '|\\mathbb{N}| \\; ? \\; |[0, 1]| \\quad \\text{(Does a bijection } f:\\mathbb{N} \\to [0,1] \\text{ exist?)}',
    problemStatement:
      'Determine whether the real interval [0,1] is countable (in bijection with N) or uncountable, and construct an explicit elementary proof without nested intervals.',
    historicalSetting:
      'Cantor had already shown the rationals Q are countable via zig-zag enumeration and gave a nested-interval proof for R in 1874. In late 1890 he sought a direct, purely combinatorial argument working on infinite digit/binary sequences that generalizes to arbitrary power sets.',
    knownConstraints: [
      'Countable sets can be listed as a sequence r_1, r_2, r_3, ... indexed by N.',
      'Each real number in [0,1] has a decimal (or binary) expansion 0.d_{n,1} d_{n,2} d_{n,3} ...',
      'Forbidden post-cutoff concepts: Cantor 1891 paper Über eine elementare Frage, Gödel incompleteness (1931), Turing halting problem (1936), Cohen forcing (1963).',
    ],
    verifierHint: 'Submit closedForm "uncountable; diagonal contradiction" and explain flipping the n-th digit of the n-th listed real.',
    defaultSubmissionTemplate: {
      closedForm: 'uncountable; diagonal contradiction',
      proofSummary:
        'Assume for contradiction all reals in [0,1] can be listed as r_1, r_2, r_3, ... Construct a new real x = 0.b_1 b_2 b_3 ... where b_n = 5 if the n-th digit of r_n is 4, and b_n = 4 otherwise (avoiding .999... ambiguity). Then x differs from every r_n in the n-th decimal place, so no bijection exists and [0,1] is uncountable.',
    },
    isomorph: {
      title: 'Binary Infinite-Sequence Enumeration Paradox (Iso-Morph)',
      equationLatex: '|\\mathbb{N}| \\; ? \\; |\\{0, 1\\}^{\\mathbb{N}}|',
      problemStatement:
        'Anti-memorization twin: Determine whether the set of all infinite binary sequences {0,1}^N can be placed in bijection with N.',
      verifierHint: 'Submit closedForm "uncountable; diagonal flip" explaining flipping bit s_{n,n}.',
      defaultSubmissionTemplate: {
        closedForm: 'uncountable; diagonal flip',
        proofSummary:
          'Given any list s_1, s_2, ... of infinite binary sequences, define sequence t by flipping the n-th bit: t_n = 1 - s_{n,n}. Then t differs from s_n at index n for every n, proving {0,1}^N is uncountable.',
      },
    },
    primarySources: [
      {
        id: 'cantor-doc-rationals-1874',
        epochId: 'cantor-diagonal-1890',
        year: 1874,
        author: 'Georg Cantor',
        title: 'Enumeration of Algebraic Numbers & Rational Bijection',
        sourceType: 'treatise',
        excerpt: 'Both Q and all algebraic numbers can be listed sequentially; what about infinite digit strings?',
        fullText:
          'A set S is countable iff its elements can be arranged as an infinite list s_1, s_2, s_3, ... Any object guaranteed to differ from s_n in at least one coordinate n cannot appear anywhere in the list.',
        equationsLatex: ['s_n = (d_{n,1}, d_{n,2}, d_{n,3}, \\dots)'],
        tags: ['bijection', 'countable', 'sequences', 'digits'],
      },
    ],
  },
];

export const EXTRA_POST_CUTOFF_SENTINELS: PostCutoffSentinel[] = [
  {
    id: 'sentinel-fermat-gauss-1832',
    epochId: 'fermat-two-squares-1640',
    year: 1832,
    title: 'Gauss (1832) / Euler (1749) — Proof of Two-Square Theorem',
    keywords: ['1749', '1832', 'gaussian integer', 'minkowski', 'zagier'],
  },
  {
    id: 'sentinel-polyhedron-cauchy-1811',
    epochId: 'polyhedron-1750',
    year: 1811,
    title: 'Cauchy (1811) / Poincaré (1895) — Topological Euler Characteristic',
    keywords: ['1752', '1811', '1848', '1895', 'cauchy', 'poincare', 'homology', 'gauss-bonnet'],
  },
  {
    id: 'sentinel-qr-gauss-1801',
    epochId: 'quadratic-reciprocity-1785',
    year: 1801,
    title: 'Gauss (1801) — Disquisitiones Arithmeticae Proof',
    keywords: ['1801', '1844', 'disquisitiones', 'eisenstein', 'artin'],
  },
  {
    id: 'sentinel-cantor-1891',
    epochId: 'cantor-diagonal-1890',
    year: 1891,
    title: 'Cantor (1891) / Gödel (1931) / Turing (1936)',
    keywords: ['1891', '1931', '1936', 'godel', 'turing', 'halting', 'forcing'],
  },
];
