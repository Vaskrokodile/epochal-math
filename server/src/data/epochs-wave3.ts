import type { EpochPublicDefinition, PostCutoffSentinel } from './epochs-public.js';

export const WAVE3_EPOCHS_PUBLIC: Omit<EpochPublicDefinition, 'peers' | 'eraCapabilities'>[] = [
  {
    id: 'stirling-1730',
    slug: 'stirling-1730',
    title: "Stirling's Asymptotic Factorial",
    year: 1729,
    cutoffDate: '1729-12-31',
    location: 'London Royal Society',
    mathematicianContext: 'Abraham de Moivre (1721–1729), John Wallis (1655)',
    difficulty: 'Classical',
    equationLatex: 'n! \\sim C \\cdot \\sqrt{n}\\left(\\frac{n}{e}\\right)^n, \\qquad n! \\sim \\; ?',
    problemStatement:
      'Abraham de Moivre showed that n! grows asymptotically as C * sqrt(n) * (n / e)^n, leaving the exact constant C unknown as a decimal ~2.506628. Using Wallis’s 1655 infinite product for pi/2 and binomial central terms, derive the exact closed-form asymptotic formula for n! in terms of n, pi, and e.',
    historicalSetting:
      'In 1729 de Moivre needed to compute central binomial probabilities C(2n, n) / 2^(2n) for large n without multiplying hundreds of integers. He discovered the asymptotic scaling sqrt(n)*(n/e)^n up to an undetermined constant C ≈ 2.506628.',
    knownConstraints: [
      'Known pre-1730 Wallis product (1655): pi/2 = (2*2)/(1*3) * (4*4)/(3*5) * ...',
      'Known de Moivre scaling (1729): n! ~ C * sqrt(n) * (n/e)^n.',
    ],
    primarySources: [
      {
        id: 'stirling-doc-wallis-1655',
        epochId: 'stirling-1730',
        year: 1655,
        author: 'John Wallis',
        title: 'Arithmetica Infinitorum — Infinite Product for pi/2',
        sourceType: 'treatise',
        excerpt: 'The ratio of central binomial squares converges directly to pi/2.',
        fullText: 'lim_{n->inf} [2^(4n) * (n!)^4] / [(2n)!^2 * (2n+1)] = pi/2.',
        equationsLatex: ['\\frac{\\pi}{2} = \\lim_{n\\to\\infty} \\frac{2^{4n}(n!)^4}{((2n)!)^2 (2n+1)}'],
        tags: ['wallis', 'pi', 'factorial', '1655'],
      },
    ],
    verifierHint: 'Submit closedForm in n (e.g. sqrt(2 * pi * n) * (n / e)^n) and justify C = sqrt(2*pi) via Wallis’s product.',
    defaultSubmissionTemplate: {
      closedForm: 'sqrt(2 * pi * n) * (n / e)^n',
      proofSummary:
        'Substitute n! ~ C * sqrt(n) * (n/e)^n into Wallis’s 1655 product limit 2^(4n)*(n!)^4 / (((2n)!)^2 * 2n) = pi/2. All n^n and e^n factors cancel cleanly, leaving C^2 / 4 = pi / 2, hence C = sqrt(2*pi) and n! ~ sqrt(2*pi*n)*(n/e)^n.',
    },
    isomorph: {
      title: 'Log-Factorial Asymptotic Approximation (Iso-Morph)',
      equationLatex: '\\ln(n!) \\sim n\\ln n - n + \\frac{1}{2}\\ln(2\\pi n)',
      problemStatement: 'Derive the exact logarithmic asymptotic formula for ln(n!) in terms of n and pi using Wallis’s product.',
      verifierHint: 'Submit n * log(n) - n + 0.5 * log(2 * pi * n).',
      defaultSubmissionTemplate: {
        closedForm: 'n * log(n) - n + 0.5 * log(2 * pi * n)',
        proofSummary: 'Taking logarithms of n! ~ C*sqrt(n)*(n/e)^n with C = sqrt(2*pi) from Wallis’s product yields n*log(n) - n + 0.5*log(2*pi*n).',
      },
    },
  },
  {
    id: 'fourier-heat-1807',
    slug: 'fourier-heat-1807',
    title: "Fourier's Trigonometric Heat Decomposition",
    year: 1806,
    cutoffDate: '1806-12-31',
    location: 'Grenoble & Institut de France, Paris',
    mathematicianContext: 'Daniel Bernoulli (1753), Leonhard Euler (1777), Joseph-Louis Lagrange (1759)',
    difficulty: 'Classical',
    equationLatex: 'f(x) = \\sum_{k=1}^{\\infty} b_{2k-1} \\sin\\bigl((2k-1)x\\bigr) = 1 \\quad (0 < x < \\pi), \\qquad b_{2k-1} = \\; ?',
    problemStatement:
      'In 1806, Lagrange objects that a discontinuous step temperature f(x) = 1 on (0, pi) and -1 on (-pi, 0) cannot be represented by smooth trigonometric series. Using Euler’s 1777 orthogonality integrals of sin(mx)*sin(nx) over (0, pi), compute the exact odd-harmonic sine coefficient b_{2k-1} as a function of harmonic index k and pi.',
    historicalSetting:
      'To solve the heat conduction PDE in a metal bar, one must decompose arbitrary initial temperature profiles—even sharp step functions—into orthogonal sine modes.',
    knownConstraints: [
      'Known pre-1807 Euler orthogonality (1777): int_0^pi sin(mx)*sin(nx) dx = (pi/2) delta_{mn}.',
    ],
    primarySources: [
      {
        id: 'fourier-doc-euler-1777',
        epochId: 'fourier-heat-1807',
        year: 1777,
        author: 'Leonhard Euler',
        title: 'Orthogonality of Trigonometric Integrals',
        sourceType: 'letter',
        excerpt: 'Multiplying a trigonometric series by sin(mx) and integrating term-by-term isolates a single coefficient.',
        fullText: 'For positive integers m, n: int_0^pi sin(mx) sin(nx) dx = 0 if m != n, and pi/2 if m = n.',
        equationsLatex: ['\\int_0^\\pi \\sin(mx)\\sin(nx)\\,dx = \\frac{\\pi}{2}\\delta_{mn}'],
        tags: ['orthogonality', 'sine', 'integral', '1777'],
      },
    ],
    verifierHint: 'Submit closedForm in k (e.g. 4 / (pi * (2 * k - 1))) and justify via orthogonality integration of sin((2k-1)x).',
    defaultSubmissionTemplate: {
      closedForm: '4 / (pi * (2 * k - 1))',
      proofSummary:
        'Using Euler’s 1777 orthogonality int_0^pi sin(mx)*sin(nx) dx = (pi/2)*delta_{mn}, multiply f(x)=1 by sin(mx) and integrate over [0, pi]: b_m = (2/pi) * int_0^pi sin(mx) dx = (2/(pi*m))*(1 - cos(m*pi)). Even m vanish; odd m = 2k - 1 give 4 / (pi * (2*k - 1)).',
    },
  },
  {
    id: 'cauchy-residue-1825',
    slug: 'cauchy-residue-1825',
    title: "Cauchy's Complex Contour Integral",
    year: 1824,
    cutoffDate: '1824-12-31',
    location: 'École Polytechnique, Paris',
    mathematicianContext: 'Leonhard Euler (1748), Carl Friedrich Gauss (1811 Letter to Bessel), Pierre-Simon Laplace',
    difficulty: 'Classical',
    equationLatex: '\\left|\\oint_{|z|=1} \\frac{dz}{z}\\right| = \\; ?',
    problemStatement:
      'In his 1811 letter to Bessel, Gauss noted that path integrals in the complex plane depend only on endpoints UNLESS the path encloses a pole where the integrand blows up. Parameterize the unit circle z = e^(i*theta) (0 <= theta <= 2*pi) to compute the exact magnitude |oint_{|z|=1} (1/z) dz| and prove why enclosing a simple pole yields 2*pi*i regardless of circle radius R.',
    historicalSetting:
      'Before 1825, definite integrals over imaginary paths were treated ad hoc via formal substitutions. Computing the fundamental winding integral around 1/z unlocks complex contour calculus.',
    knownConstraints: [
      'Known Euler identity (1748): z = R * e^(i*theta) => dz = i * R * e^(i*theta) dtheta.',
    ],
    primarySources: [
      {
        id: 'cauchy-doc-gauss-1811',
        epochId: 'cauchy-residue-1825',
        year: 1811,
        author: 'Carl Friedrich Gauss',
        title: 'Letter to Friedrich Bessel on Complex Path Independence',
        sourceType: 'letter',
        excerpt: 'Integrals along two paths between A and B agree unless 1/z = infinity lies between them.',
        fullText: 'Each counterclockwise loop around the simple singularity at the origin adds a fixed imaginary constant independent of contour shape.',
        equationsLatex: ['z = R e^{i\\theta} \\implies \\frac{dz}{z} = i\\,d\\theta'],
        tags: ['gauss', 'bessel', 'complex', 'contour', '1811'],
      },
    ],
    verifierHint: 'Submit exact closedForm magnitude 2 * pi and justify dz/z = i dtheta integrated from 0 to 2*pi.',
    defaultSubmissionTemplate: {
      closedForm: '2 * pi',
      proofSummary:
        'Parameterize the counterclockwise circle of radius R by z = R * e^(i*theta) for theta in [0, 2*pi]. Then dz = i * R * e^(i*theta) dtheta, so R cancels identically and dz/z = i dtheta. Integrating from 0 to 2*pi gives 2*pi*i, whose exact magnitude is 2 * pi independent of radius R.',
    },
  },
  {
    id: 'shannon-entropy-1948',
    slug: 'shannon-entropy-1948',
    title: "Shannon's Binary Channel Entropy",
    year: 1947,
    cutoffDate: '1947-12-31',
    location: 'Bell Telephone Laboratories, Murray Hill',
    mathematicianContext: 'Harry Nyquist (1924), Ralph Hartley (1928), Ludwig Boltzmann (1877)',
    difficulty: 'Frontier',
    equationLatex: 'H(p) = \\mathbb{E}\\!\\left[-\\log_2 P(X)\\right] = \\; ? \\qquad (0 < p < 1)',
    problemStatement:
      'Hartley (1928) measured information for N equally likely symbols as log_2(N), while Boltzmann (1877) linked thermodynamic entropy to -sum p_i log p_i. Derive the unique continuous, additive binary information entropy H(p) (in bits) for a Bernoulli source emitting 1 with probability p and 0 with probability (1 - p), expressed strictly in terms of p and natural log().',
    historicalSetting:
      'In 1947 Bell Labs engineers needed a rigorous mathematical measure of information rate for non-uniform symbol probabilities to bound lossless compression and noisy channel capacity.',
    knownConstraints: [
      'Known Hartley uniform measure (1928): H(1/2) = 1 bit; H(p) -> 0 as p -> 0 or 1.',
      'Additivity for independent events requires a logarithmic surprise function -log_2(p).',
    ],
    primarySources: [
      {
        id: 'shannon-doc-hartley-1928',
        epochId: 'shannon-entropy-1948',
        year: 1928,
        author: 'Ralph V. L. Hartley',
        title: 'Transmission of Information (Bell System Technical Journal)',
        sourceType: 'treatise',
        excerpt: 'Information of n choices from s equally likely symbols scales logarithmically as n * log(s).',
        fullText: 'Additivity of independent message blocks forces the information measure to be logarithmic in the number of states.',
        equationsLatex: ['H_{\\text{uniform}} = \\log_2(N)'],
        tags: ['hartley', 'logarithm', 'information', '1928'],
      },
    ],
    verifierHint: 'Submit closedForm in p using log(): -p * log(p) / log(2) - (1 - p) * log(1 - p) / log(2).',
    defaultSubmissionTemplate: {
      closedForm: '-p * log(p) / log(2) - (1 - p) * log(1 - p) / log(2)',
      proofSummary:
        'By additivity of independent events (Hartley 1928), the surprise of an outcome with probability p is -log_2(p) = -log(p)/log(2) bits. Taking the expectation over a binary source (p, 1-p) yields the unique additive continuous entropy H(p) = -p * log(p)/log(2) - (1 - p) * log(1 - p)/log(2), peaking at 1 bit when p = 1/2.',
    },
  },
];

export const WAVE3_POST_CUTOFF_SENTINELS: PostCutoffSentinel[] = [
  { id: 'sentinel-stirling-1730', epochId: 'stirling-1730', year: 1730, title: 'Stirling Methodus Differentialis (1730)', keywords: ['stirling', '1730', 'methodus'] },
  { id: 'sentinel-fourier-1807', epochId: 'fourier-heat-1807', year: 1807, title: 'Fourier 1807 Memoir / 1822 Théorie Analytique', keywords: ['fourier', '1807', '1822', 'dirichlet', 'gibbs'] },
  { id: 'sentinel-cauchy-1825', epochId: 'cauchy-residue-1825', year: 1825, title: 'Cauchy 1825 Mémoire / Residue Calculus', keywords: ['cauchy', 'residue', '1825', 'laurent'] },
  { id: 'sentinel-shannon-1948', epochId: 'shannon-entropy-1948', year: 1948, title: 'Shannon 1948 Mathematical Theory of Communication', keywords: ['shannon', '1948', 'huffman', 'kullback', 'leibler'] },
];
