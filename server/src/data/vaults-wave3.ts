import type { SealedEpochVault } from './vaults-sealed.js';

export const WAVE3_SEALED_VAULTS: Record<string, SealedEpochVault> = {
  'stirling-1730': {
    anachronismKeywords: ['stirling', '1730', 'laplace method', 'saddle point', 'gamma function'],
    dossier: {
      epochId: 'stirling-1730',
      solvedYear: 1730,
      solverName: 'James Stirling & Abraham de Moivre (1730)',
      breakthroughSummary:
        'Plugging de Moivre’s scaling n! ~ C*sqrt(n)*(n/e)^n into Wallis’s 1655 infinite product cancels all exponential terms and locks C^2 / 4 = pi/2, revealing C = sqrt(2*pi).',
      keyInsightLatex: 'n! \\sim \\sqrt{2\\pi n}\\left(\\frac{n}{e}\\right)^n',
      cognitiveLeap:
        'Bridging discrete combinatorics (factorials) with circle geometry (pi) via Wallis’s central binomial ratio.',
      deadEnds: [
        {
          id: 'st-de-1',
          mathematician: 'Empirical Log-Sum Tables',
          year: 1721,
          approach: 'Fitting decimal constants C ≈ 2.5066 numerically',
          whyItStalled: 'Recognized C ≈ 2.506628 without identifying it symbolically as sqrt(2*pi).',
        },
      ],
      dagNodes: [
        { id: 's1', label: 'Wallis Product (1655)', kind: 'prerequisite', yearLabel: '1655', summary: 'Central binomial squares converge to pi/2.', x: 80, y: 110 },
        { id: 's2', label: 'de Moivre Scaling (1729)', kind: 'prerequisite', yearLabel: '1729', summary: 'n! ~ C*sqrt(n)*(n/e)^n up to unknown C.', x: 80, y: 220 },
        { id: 's3', label: 'Pivot: Ratio Cancellation C^2/4 = pi/2', kind: 'pivot', yearLabel: '1730', summary: 'All n^n and e^n factors cancel inside Wallis ratio.', x: 340, y: 155 },
        { id: 's4', label: 'Theorem: n! ~ sqrt(2*pi*n)*(n/e)^n', kind: 'theorem', yearLabel: '1730', summary: 'Exact asymptotic factorial.', equationLatex: '\\sqrt{2\\pi n}(n/e)^n', x: 580, y: 155 },
      ],
      dagEdges: [
        { from: 's1', to: 's3', relation: 'enables' },
        { from: 's2', to: 's3', relation: 'enables' },
        { from: 's3', to: 's4', relation: 'proves' },
      ],
      derivationSteps: [
        {
          stepNumber: 1,
          title: 'Substitute de Moivre Scaling into Wallis Ratio',
          intuition: 'Write (n!)^4 and ((2n)!)^2 asymptotically so every exponential term cancels identically.',
          mathLatex: '\\frac{2^{4n}(n!)^4}{((2n)!)^2 \\cdot 2n} \\sim \\frac{2^{4n} C^4 n^2 (n/e)^{4n}}{C^2 (2n) (2n/e)^{4n} \\cdot 2n} = \\frac{C^2}{4}',
          formalCheck: 'Exact algebraic cancellation for all n -> infinity.',
          cognitiveMove: 'Use an already-known transcendental limit (Wallis) to pin down an unknown multiplicative constant.',
        },
        {
          stepNumber: 2,
          title: 'Solve C^2 / 4 = pi / 2',
          intuition: 'Equating C^2 / 4 to Wallis’s pi/2 immediately yields C = sqrt(2*pi).',
          mathLatex: 'C = \\sqrt{2\\pi} \\implies n! \\sim \\sqrt{2\\pi n}\\left(\\frac{n}{e}\\right)^n',
          formalCheck: 'At n=10: true 10! = 3,628,800 vs Stirling 3,598,696 (0.83% error, vanishing as 1/(12n)).',
          cognitiveMove: 'Identify the transcendental constant symbolically.',
        },
      ],
      historicalVsModernNote: 'Modern proofs use Laplace’s saddle-point method on Gamma(n+1); Stirling and de Moivre achieved it using only Wallis’s 1655 product.',
      verificationSummary: 'Verified across canonical & cryptographically randomized n values.',
    },
    baseTrainingSequences: [
      {
        id: 'stirling-seq-1',
        kind: 'historical_derivation',
        title: 'Stirling Constant Identification via Wallis',
        prompt: 'Pin down the constant C in n! ~ C*sqrt(n)*(n/e)^n using Wallis’s 1655 product.',
        completion: '<THOUGHT>Substitute n! ~ C*sqrt(n)*(n/e)^n into Wallis ratio 2^(4n)(n!)^4 / ((2n)!^2 * 2n) = pi/2. Exponentials cancel leaving C^2/4 = pi/2 -> C = sqrt(2*pi).</THOUGHT>\n<ANSWER>sqrt(2 * pi * n) * (n / e)^n</ANSWER>',
        fullText: '',
      },
    ],
  },

  'fourier-heat-1807': {
    anachronismKeywords: ['fourier', 'dirichlet', 'gibbs phenomenon', 'lebesgue', 'hilbert space', '1822'],
    dossier: {
      epochId: 'fourier-heat-1807',
      solvedYear: 1807,
      solverName: 'Joseph Fourier (1807 Memoir to Institut de France)',
      breakthroughSummary:
        'Using Euler’s 1777 sine orthogonality, even a discontinuous square wave decomposes cleanly into orthogonal harmonics with odd coefficients 4 / (pi * (2*k - 1)).',
      keyInsightLatex: 'b_{2k-1} = \\frac{4}{\\pi (2k - 1)}',
      cognitiveLeap:
        'Realizing that infinite trigonometric series can represent discontinuous piecewise functions via term-by-term orthogonal projection.',
      deadEnds: [
        {
          id: 'fr-de-1',
          mathematician: 'Lagrange (1759–1807 Objection)',
          year: 1759,
          approach: 'Claiming sums of smooth sines cannot match corners or jumps',
          whyItStalled: 'Confused finite trigonometric polynomials with infinite convergent trigonometric series.',
        },
      ],
      dagNodes: [
        { id: 'fr1', label: 'Euler Sine Orthogonality (1777)', kind: 'prerequisite', yearLabel: '1777', summary: 'int_0^pi sin(mx)sin(nx) dx = (pi/2) delta_{mn}.', x: 80, y: 120 },
        { id: 'fr2', label: 'Pivot: Project Step f(x)=1 onto sin(mx)', kind: 'pivot', yearLabel: '1807', summary: 'Integrate (2/pi)*int_0^pi sin(mx) dx = (2/(pi*m))(1-cos(m*pi)).', x: 330, y: 120 },
        { id: 'fr3', label: 'Harmonic Decay b_{2k-1} = 4/(pi*(2k-1))', kind: 'theorem', yearLabel: '1807', summary: 'Exact odd-harmonic spectrum of the square wave.', equationLatex: '\\frac{4}{\\pi(2k-1)}', x: 580, y: 120 },
      ],
      dagEdges: [
        { from: 'fr1', to: 'fr2', relation: 'enables' },
        { from: 'fr2', to: 'fr3', relation: 'proves' },
      ],
      derivationSteps: [
        {
          stepNumber: 1,
          title: 'Project onto Mode m via Orthogonality',
          intuition: 'Multiply f(x)=1 by sin(mx) and integrate over (0, pi) to zero out all other harmonics.',
          mathLatex: 'b_m = \\frac{2}{\\pi}\\int_0^\\pi \\sin(mx)\\,dx = \\frac{2}{\\pi m}(1 - \\cos(m\\pi))',
          formalCheck: 'Even m give 1 - 1 = 0; odd m = 2k - 1 give 1 - (-1) = 2.',
          cognitiveMove: 'Treat function space as orthogonal coordinate projection.',
        },
      ],
      historicalVsModernNote: 'Launched harmonic analysis, signal processing, and modern PDE spectral methods.',
      verificationSummary: 'Verified across canonical & randomized harmonic indices k.',
    },
    baseTrainingSequences: [
      {
        id: 'fourier-seq-1',
        kind: 'historical_derivation',
        title: 'Square Wave Harmonic Projection',
        prompt: 'Compute odd-harmonic sine coefficients b_{2k-1} for f(x)=1 on (0, pi).',
        completion: '<THOUGHT>By Euler orthogonality, b_m = (2/pi) int_0^pi sin(mx) dx = (2/(pi*m))*(1 - cos(m*pi)). For odd m = 2k-1 this equals 4 / (pi * (2*k - 1)).</THOUGHT>\n<ANSWER>4 / (pi * (2 * k - 1))</ANSWER>',
        fullText: '',
      },
    ],
  },

  'cauchy-residue-1825': {
    anachronismKeywords: ['cauchy', 'residue', 'laurent', 'riemann surface', '1825'],
    dossier: {
      epochId: 'cauchy-residue-1825',
      solvedYear: 1825,
      solverName: 'Augustin-Louis Cauchy (1825 Mémoire)',
      breakthroughSummary:
        'Parameterizing z = R*e^(i*theta) makes R cancel identically in dz/z = i dtheta, yielding the universal topological winding integral 2*pi*i (magnitude 2*pi).',
      keyInsightLatex: '\\oint_{|z|=R} \\frac{dz}{z} = \\int_0^{2\\pi} i\\,d\\theta = 2\\pi i',
      cognitiveLeap:
        'Recognizing that the pole integral is scale-invariant (independent of R) and counts topological winding around singularities.',
      deadEnds: [
        {
          id: 'c-de-1',
          mathematician: 'Naive Antiderivative log(z)',
          year: 1810,
          approach: 'Evaluating log(e^(2*pi*i)) - log(1) = 0',
          whyItStalled: 'Ignored the multi-valued branch jump of complex logarithm around the origin.',
        },
      ],
      dagNodes: [
        { id: 'c1', label: 'Euler Complex Exponential (1748)', kind: 'prerequisite', yearLabel: '1748', summary: 'z = R e^(i*theta) parameterizes circles.', x: 80, y: 120 },
        { id: 'c2', label: 'Pivot: Scale-Invariant Cancellation dz/z = i dtheta', kind: 'pivot', yearLabel: '1825', summary: 'Radius R cancels out identically.', x: 330, y: 120 },
        { id: 'c3', label: 'Fundamental Pole Integral |oint dz/z| = 2*pi', kind: 'theorem', yearLabel: '1825', summary: 'Foundation of complex residue calculus.', equationLatex: '2\\pi', x: 580, y: 120 },
      ],
      dagEdges: [
        { from: 'c1', to: 'c2', relation: 'enables' },
        { from: 'c2', to: 'c3', relation: 'proves' },
      ],
      derivationSteps: [
        {
          stepNumber: 1,
          title: 'Parameterize & Cancel Radius R',
          intuition: 'Set z = R*e^(i*theta) -> dz/z = (i*R*e^(i*theta) dtheta)/(R*e^(i*theta)) = i dtheta.',
          mathLatex: '\\int_0^{2\\pi} i\\,d\\theta = 2\\pi i, \\qquad |2\\pi i| = 2\\pi',
          formalCheck: 'Exact magnitude 2*pi for every radius R > 0.',
          cognitiveMove: 'Expose topological invariance through polar complex parameterization.',
        },
      ],
      historicalVsModernNote: 'Foundation of complex analysis, residue calculus, and spectral contour methods.',
      verificationSummary: 'Verified exact symbolic 2*pi equivalence.',
    },
    baseTrainingSequences: [
      {
        id: 'cauchy-seq-1',
        kind: 'historical_derivation',
        title: 'Unit Circle Complex Pole Integral',
        prompt: 'Evaluate |oint_{|z|=1} dz/z| via z = e^(i*theta).',
        completion: '<THOUGHT>With z = R*e^(i*theta), dz/z = i dtheta independent of R. Integrating 0..2*pi gives 2*pi*i, with exact magnitude 2 * pi.</THOUGHT>\n<ANSWER>2 * pi</ANSWER>',
        fullText: '',
      },
    ],
  },

  'shannon-entropy-1948': {
    anachronismKeywords: ['shannon', '1948', 'huffman', 'kullback', 'cross-entropy', 'kl divergence'],
    dossier: {
      epochId: 'shannon-entropy-1948',
      solvedYear: 1948,
      solverName: 'Claude E. Shannon (1948 Bell System Technical Journal)',
      breakthroughSummary:
        'Combining Hartley’s logarithmic additivity with expectation over non-uniform symbol probabilities yields the unique binary entropy H(p) = -p log_2(p) - (1-p) log_2(1-p).',
      keyInsightLatex: 'H(p) = -p\\log_2 p - (1-p)\\log_2(1-p)',
      cognitiveLeap:
        'Formalizing information content independently of semantic meaning as the expected logarithmic surprise in bits.',
      deadEnds: [
        {
          id: 'sh-de-1',
          mathematician: 'Linear Uncertainty Heuristic 4*p*(1-p)',
          year: 1935,
          approach: 'Measuring binary uncertainty by Bernoulli variance p(1-p)',
          whyItStalled: 'Fails additivity H(X,Y) = H(X) + H(Y) for independent symbol streams.',
        },
      ],
      dagNodes: [
        { id: 'sh1', label: 'Hartley Log Measure (1928)', kind: 'prerequisite', yearLabel: '1928', summary: 'Uniform information scales as log_2(N).', x: 80, y: 120 },
        { id: 'sh2', label: 'Pivot: Expected Logarithmic Surprise', kind: 'pivot', yearLabel: '1948', summary: 'Weight -log_2(p_i) by probability p_i.', x: 330, y: 120 },
        { id: 'sh3', label: 'Binary Entropy H(p)', kind: 'theorem', yearLabel: '1948', summary: 'Exact lossless compression bound in bits.', equationLatex: '-p\\log_2 p - (1-p)\\log_2(1-p)', x: 580, y: 120 },
      ],
      dagEdges: [
        { from: 'sh1', to: 'sh2', relation: 'enables' },
        { from: 'sh2', to: 'sh3', relation: 'proves' },
      ],
      derivationSteps: [
        {
          stepNumber: 1,
          title: 'Take Expected Bit-Surprise Over (p, 1-p)',
          intuition: 'Outcome 1 carries -log_2(p) bits with probability p; outcome 0 carries -log_2(1-p) bits with probability 1-p.',
          mathLatex: 'H(p) = -p\\frac{\\ln p}{\\ln 2} - (1-p)\\frac{\\ln(1-p)}{\\ln 2}',
          formalCheck: 'Satisfies H(0.5) = 1.0 bit, H(p) = H(1-p), and strict additivity.',
          cognitiveMove: 'Generalize uniform Hartley count to non-uniform probability expectations.',
        },
      ],
      historicalVsModernNote: 'Launched digital communication, data compression, and modern cross-entropy neural network training.',
      verificationSummary: 'Verified across canonical & randomized p in (0, 1).',
    },
    baseTrainingSequences: [
      {
        id: 'shannon-seq-1',
        kind: 'historical_derivation',
        title: 'Binary Information Entropy Derivation',
        prompt: 'Derive the additive binary information entropy H(p) in bits using log().',
        completion: '<THOUGHT>Additivity forces logarithmic surprise -log(p)/log(2). Taking expectation over Bernoulli(p) gives -p * log(p) / log(2) - (1 - p) * log(1 - p) / log(2).</THOUGHT>\n<ANSWER>-p * log(p) / log(2) - (1 - p) * log(1 - p) / log(2)</ANSWER>',
        fullText: '',
      },
    ],
  },
};
