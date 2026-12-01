import type { SealedEpochVault } from './vaults-sealed.js';

export const EXTRA_SEALED_VAULTS: Record<string, SealedEpochVault> = {
  'fermat-two-squares-1640': {
    anachronismKeywords: ['gaussian integer', 'z[i]', 'minkowski', 'zagier', '1749', '1832'],
    dossier: {
      epochId: 'fermat-two-squares-1640',
      solvedYear: 1640,
      solverName: 'Pierre de Fermat (1640 Announcement) / Euler (1749 Proof)',
      breakthroughSummary:
        'Squares mod 4 can only be 0 or 1, ruling out p ≡ 3 (mod 4) immediately; for p ≡ 1 (mod 4), Fermat’s infinite descent shrinks a multiple k*p = a^2 + b^2 down to k = 1.',
      keyInsightLatex: 'p = a^2 + b^2 \\iff p \\equiv 1 \\pmod 4 \\quad (p \\text{ odd prime})',
      cognitiveLeap:
        'Combining modular arithmetic obstruction (necessary condition) with infinite descent on the multiplier k (sufficiency) split an infinite Diophantine search into a clean congruence law.',
      deadEnds: [
        {
          id: 'f-de-1',
          mathematician: 'Empirical Table Makers',
          year: 1625,
          approach: 'Listing squares by trial up to 1,000',
          whyItStalled: 'Spotted the 4k+1 pattern without explaining why 4k+3 fails or why every 4k+1 succeeds.',
        },
      ],
      dagNodes: [
        { id: 'f1', label: 'Squares Mod 4 ∈ {0, 1}', kind: 'prerequisite', yearLabel: '1621', summary: 'n^2 ≡ 0 or 1 (mod 4) blocks a^2+b^2 ≡ 3 (mod 4).', x: 80, y: 100 },
        { id: 'f2', label: 'Brahmagupta Product Identity', kind: 'prerequisite', yearLabel: '1625', summary: 'Sums of two squares are closed under multiplication.', x: 80, y: 220 },
        { id: 'f3', label: 'Pivot: Infinite Descent on k*p', kind: 'pivot', yearLabel: '1640', summary: 'Start from k*p = a^2+b^2 and strictly decrease k until k = 1.', x: 320, y: 140 },
        { id: 'f4', label: 'Theorem: p = a^2 + b^2 ⇔ p ≡ 1 (mod 4)', kind: 'theorem', yearLabel: '1640', summary: 'Exact characterization of odd primes as sums of two squares.', equationLatex: 'p \\equiv 1 \\pmod 4', x: 560, y: 140 },
      ],
      dagEdges: [
        { from: 'f1', to: 'f3', relation: 'enables' },
        { from: 'f2', to: 'f3', relation: 'enables' },
        { from: 'f3', to: 'f4', relation: 'proves' },
      ],
      derivationSteps: [
        {
          stepNumber: 1,
          title: 'Rule Out p ≡ 3 (mod 4) via Parity of Squares',
          intuition: 'Any square is 0 or 1 mod 4, so a^2 + b^2 ∈ {0, 1, 2} mod 4.',
          mathLatex: 'a^2 + b^2 \\not\\equiv 3 \\pmod 4',
          formalCheck: 'Eliminates 3, 7, 11, 19, 23, 31 immediately.',
          cognitiveMove: 'Apply modular invariance as a sharp necessary obstruction.',
        },
        {
          stepNumber: 2,
          title: 'Establish a Multiple k*p = a^2 + b^2 and Descend',
          intuition: 'Using Wilson/Fermat congruence for p = 4m+1 gives a starting multiple k*p = a^2 + b^2 with 1 <= k < p; reducing a, b mod k strictly shrinks k.',
          mathLatex: 'k p = a^2 + b^2 \\xrightarrow{\\text{descent}} 1 \\cdot p = x^2 + y^2',
          formalCheck: 'Verified across all odd primes up to 100 (5, 13, 17, 29, 37, 41, ...).',
          cognitiveMove: 'Fermat’s infinite descent terminates at k = 1.',
        },
      ],
      historicalVsModernNote:
        'Euler published the first complete descent proof in 1749; Gauss (1832) gave an algebraic factorization proof in the Gaussian integers Z[i].',
      verificationSummary: 'Verified: p mod 4 = 1 characterizes all odd primes expressible as a^2 + b^2.',
    },
    baseTrainingSequences: [
      {
        id: 'fermat-seq-1',
        kind: 'historical_derivation',
        title: 'Congruence Obstruction & Descent for Two Squares (1640)',
        prompt: 'Which odd primes p satisfy p = a^2 + b^2 under pre-1641 arithmetic?',
        completion:
          '<THOUGHT>Every integer square is 0 or 1 mod 4, so a^2 + b^2 cannot equal 3 mod 4. For p ≡ 1 mod 4, infinite descent on k*p = a^2 + b^2 reaches k = 1.</THOUGHT>\n<ANSWER>p mod 4 = 1</ANSWER>',
        fullText: '',
      },
    ],
  },

  'polyhedron-1750': {
    anachronismKeywords: ['cauchy', 'poincare', 'homology', 'gauss-bonnet', '1811', '1895'],
    dossier: {
      epochId: 'polyhedron-1750',
      solvedYear: 1750,
      solverName: 'Leonhard Euler (Letter to Goldbach, Nov 1750)',
      breakthroughSummary:
        'Flattening any convex polyhedron into a planar network and deleting edges one by one preserves V - E + F until a single spanning tree remains, proving V - E + F = 2.',
      keyInsightLatex: 'V - E + F = 2',
      cognitiveLeap:
        'Discovering the first topological invariant of 3D solids: continuous stretching changes edge lengths and angles, yet V - E + F stays locked at 2.',
      deadEnds: [
        {
          id: 'poly-de-1',
          mathematician: 'Classical Metric Solid Geometry',
          year: 1740,
          approach: 'Classifying polyhedra solely by regular face symmetry & angles',
          whyItStalled: 'Focused on metric regularity instead of combinatorial incidence of V, E, and F.',
        },
      ],
      dagNodes: [
        { id: 'po1', label: 'Platonic & Prism Table', kind: 'prerequisite', yearLabel: '1749', summary: 'All convex solids give V - E + F = 2.', x: 80, y: 110 },
        { id: 'po2', label: 'Pivot: Edge-Deletion Invariance', kind: 'pivot', yearLabel: '1750', summary: 'Removing an edge merges 2 faces: ΔE = -1, ΔF = -1 -> Δ(V-E+F) = 0.', x: 320, y: 110 },
        { id: 'po3', label: 'Spanning Tree Base Case', kind: 'theorem', yearLabel: '1750', summary: 'Tree has E = V - 1 and F = 1 outer face -> V - (V-1) + 1 = 2.', equationLatex: 'V - E + F = 2', x: 560, y: 110 },
      ],
      dagEdges: [
        { from: 'po1', to: 'po2', relation: 'enables' },
        { from: 'po2', to: 'po3', relation: 'proves' },
      ],
      derivationSteps: [
        {
          stepNumber: 1,
          title: 'Project Convex Polyhedron to a Planar Network',
          intuition: 'Remove one face (counted as the unbounded exterior region) and stretch the edges flat without crossings.',
          mathLatex: 'V_{\\text{planar}} = V,\\; E_{\\text{planar}} = E,\\; F_{\\text{planar}} = F',
          formalCheck: 'Preserves all counts V, E, F.',
          cognitiveMove: 'Translate 3D solid into a 2D combinatorial graph.',
        },
        {
          stepNumber: 2,
          title: 'Collapse Cycles & Evaluate Tree Base Case',
          intuition: 'Deleting an edge on a cycle removes 1 edge and merges 2 faces, keeping V - E + F unchanged until a tree remains.',
          mathLatex: 'E_{\\text{tree}} = V - 1,\\; F_{\\text{tree}} = 1 \\implies V - (V-1) + 1 = 2',
          formalCheck: 'Verified across all 5 Platonic solids, prisms, and pyramids.',
          cognitiveMove: 'Use invariant reduction to a trivial base case.',
        },
      ],
      historicalVsModernNote:
        'Euler’s 1752 proof had subtle edge-cases on non-convex solids; Cauchy (1811) formalized the planar flattening proof, and Poincaré generalized it to Euler characteristic χ = 2 - 2g.',
      verificationSummary: 'Verified: V - E + F = 2 holds across all convex polyhedra.',
    },
    baseTrainingSequences: [
      {
        id: 'poly-seq-1',
        kind: 'historical_derivation',
        title: 'Edge-Deletion Invariance for Convex Polyhedra (1750)',
        prompt: 'Find and prove the invariant V - E + F for convex polyhedra.',
        completion:
          '<THOUGHT>Flatten the polyhedron by removing one face. Deleting an edge merges two faces (ΔE=-1, ΔF=-1), preserving V-E+F down to a tree with V vertices, V-1 edges, and 1 outer face: V-(V-1)+1 = 2.</THOUGHT>\n<ANSWER>2</ANSWER>',
        fullText: '',
      },
    ],
  },

  'quadratic-reciprocity-1785': {
    anachronismKeywords: ['disquisitiones', 'eisenstein', 'artin', '1801', '1844'],
    dossier: {
      epochId: 'quadratic-reciprocity-1785',
      solvedYear: 1785,
      solverName: 'Euler (1783) & Legendre (1785 Formulation) / Gauss (1796 Proof)',
      breakthroughSummary:
        'Testing quadratic residues via Euler’s criterion shows (p/q) and (q/p) match whenever p or q is 1 (mod 4) and flip sign precisely when both p ≡ q ≡ 3 (mod 4).',
      keyInsightLatex: '\\left(\\frac{p}{q}\\right)\\left(\\frac{q}{p}\\right) = (-1)^{\\frac{p-1}{2}\\cdot\\frac{q-1}{2}}',
      cognitiveLeap:
        'Discovering deep hidden reciprocity between two seemingly independent modular worlds (mod p vs mod q) governed solely by parity mod 4.',
      deadEnds: [
        {
          id: 'qr-de-1',
          mathematician: 'Case-by-Case Divisor Searches',
          year: 1775,
          approach: 'Cataloging prime divisors of x^2 - a separately for each a',
          whyItStalled: 'Hid the symmetric two-variable involution between p and q.',
        },
      ],
      dagNodes: [
        { id: 'q1', label: 'Euler Criterion a^((p-1)/2) mod p', kind: 'prerequisite', yearLabel: '1755', summary: 'Computes quadratic residue sign ±1 deterministically.', x: 80, y: 110 },
        { id: 'q2', label: 'Pivot: Modulo-4 Parity Symmetry', kind: 'pivot', yearLabel: '1785', summary: 'Product (p/q)(q/p) = -1 iff p ≡ q ≡ 3 (mod 4).', x: 330, y: 110 },
        { id: 'q3', label: 'Theorem: Quadratic Reciprocity', kind: 'theorem', yearLabel: '1785 / 1796', summary: '(p/q)(q/p) = (-1)^(((p-1)/2)*((q-1)/2)).', equationLatex: '(-1)^{\\frac{p-1}{2}\\frac{q-1}{2}}', x: 580, y: 110 },
      ],
      dagEdges: [
        { from: 'q1', to: 'q2', relation: 'enables' },
        { from: 'q2', to: 'q3', relation: 'proves' },
      ],
      derivationSteps: [
        {
          stepNumber: 1,
          title: 'Compute Legendre Matrix via Euler’s Criterion',
          intuition: 'Evaluate (p/q) ≡ p^((q-1)/2) (mod q) for odd prime pairs (3,5), (3,7), (5,7), (7,11).',
          mathLatex: '\\left(\\frac{3}{7}\\right)\\left(\\frac{7}{3}\\right) = (-1)(+1) = -1',
          formalCheck: 'Sign flips only when both (p-1)/2 and (q-1)/2 are odd.',
          cognitiveMove: 'Isolate the exact parity condition triggering asymmetry.',
        },
        {
          stepNumber: 2,
          title: 'Encode the Parity Flip as an Exponent of (-1)',
          intuition: 'The product ((p-1)/2)*((q-1)/2) is odd iff both p and q are 3 (mod 4).',
          mathLatex: '\\left(\\frac{p}{q}\\right)\\left(\\frac{q}{p}\\right) = (-1)^{\\frac{p-1}{2}\\cdot\\frac{q-1}{2}}',
          formalCheck: 'Verified across all distinct odd prime pairs <= 29.',
          cognitiveMove: 'Compress case table into an exact algebraic sign law.',
        },
      ],
      historicalVsModernNote:
        'Gauss called it the "theorema aureum" (golden theorem) and published eight different proofs starting in his 1801 Disquisitiones Arithmeticae.',
      verificationSummary: 'Verified: (-1)^(((p-1)/2)*((q-1)/2)) matches Euler’s criterion on all tested odd prime pairs.',
    },
    baseTrainingSequences: [
      {
        id: 'qr-seq-1',
        kind: 'historical_derivation',
        title: 'Euler Criterion & Mod-4 Parity Sign Flip (1785)',
        prompt: 'Find the closed-form reciprocity law for (p/q)(q/p) across distinct odd primes p and q.',
        completion:
          '<THOUGHT>Using Euler’s criterion p^((q-1)/2) mod q across small odd primes reveals (p/q) and (q/p) oppose iff p ≡ q ≡ 3 (mod 4), i.e. ((p-1)/2)*((q-1)/2) is odd.</THOUGHT>\n<ANSWER>(-1)^(((p-1)/2)*((q-1)/2))</ANSWER>',
        fullText: '',
      },
    ],
  },

  'cantor-diagonal-1890': {
    anachronismKeywords: ['godel', 'turing', 'halting', 'forcing', '1891', '1931', '1936'],
    dossier: {
      epochId: 'cantor-diagonal-1890',
      solvedYear: 1891,
      solverName: 'Georg Cantor (1891 Diagonal Argument)',
      breakthroughSummary:
        'Assuming any complete list r_1, r_2, ... of [0,1], altering the n-th digit of r_n produces a valid real number missing from every row — proving uncountability in three lines.',
      keyInsightLatex: 'x = 0.b_1 b_2 b_3 \\cdots,\\; b_n \\neq d_{n,n} \\implies \\forall n,\\; x \\neq r_n',
      cognitiveLeap:
        'Using self-reference along the diagonal (index n vs row n) diagonalizes out of ANY putative enumeration without needing topology or nested intervals.',
      deadEnds: [
        {
          id: 'can-de-1',
          mathematician: 'Exhaustive Enumeration Attempts',
          year: 1873,
          approach: 'Trying to generalize the zig-zag rational enumeration to infinite decimals',
          whyItStalled: 'Rational zig-zags work because Q is a countable union of finite denominators; infinite decimals branch uncountably.',
        },
      ],
      dagNodes: [
        { id: 'ca1', label: 'Countable Listing Hypothesis', kind: 'prerequisite', yearLabel: '1874', summary: 'Assume bijection n -> r_n = 0.d_{n,1}d_{n,2}...', x: 80, y: 110 },
        { id: 'ca2', label: 'Pivot: Diagonal Digit Perturbation', kind: 'pivot', yearLabel: '1890-1891', summary: 'Choose b_n = 5 if d_{n,n}=4 else 4 (avoids .999... edge case).', x: 330, y: 110 },
        { id: 'ca3', label: 'Theorem: |[0,1]| > |N|', kind: 'theorem', yearLabel: '1891', summary: 'Constructed real x differs from r_n at position n -> uncountable.', equationLatex: '|\\mathbb{R}| > |\\mathbb{N}|', x: 580, y: 110 },
      ],
      dagEdges: [
        { from: 'ca1', to: 'ca2', relation: 'enables' },
        { from: 'ca2', to: 'ca3', relation: 'proves' },
      ],
      derivationSteps: [
        {
          stepNumber: 1,
          title: 'Assume a Complete Listing of [0,1]',
          intuition: 'Write each real r_n as an infinite decimal expansion in a countable table.',
          mathLatex: 'r_n = 0.d_{n,1} d_{n,2} d_{n,3} \\cdots',
          formalCheck: 'Every element of [0,1] must appear at some finite row index n.',
          cognitiveMove: 'Set up proof by contradiction against any arbitrary enumeration.',
        },
        {
          stepNumber: 2,
          title: 'Construct the Anti-Diagonal Real Number',
          intuition: 'Pick digit b_n ∈ {4, 5} differing from d_{n,n} so trailing 0s/9s ambiguity never occurs.',
          mathLatex: 'b_n = \\begin{cases} 5 & d_{n,n} = 4 \\\\ 4 & d_{n,n} \\neq 4 \\end{cases}',
          formalCheck: 'For every n >= 1, x differs from r_n in the n-th digit -> contradiction.',
          cognitiveMove: 'Diagonalize across index n to escape every row simultaneously.',
        },
      ],
      historicalVsModernNote:
        'Cantor’s diagonal method became the universal template behind Russell’s paradox, Gödel’s incompleteness theorem, and Turing’s proof of the undecidability of the Halting Problem.',
      verificationSummary: 'Verified: uncountability proved via anti-diagonal construction.',
    },
    baseTrainingSequences: [
      {
        id: 'cantor-seq-1',
        kind: 'historical_derivation',
        title: 'Diagonal Contradiction for Uncountability of [0,1] (1890)',
        prompt: 'Prove whether [0,1] is countable or uncountable without nested intervals.',
        completion:
          '<THOUGHT>List any putative bijection r_1, r_2, ... as decimals. Define x with n-th digit 5 if d_{n,n}=4 else 4. Then x differs from every r_n at digit n and avoids .999... ambiguity.</THOUGHT>\n<ANSWER>uncountable; diagonal contradiction</ANSWER>',
        fullText: '',
      },
    ],
  },
};
