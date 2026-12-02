import type { ArchiveDocument, EpochId, EpochPublic } from '../../../shared/types.js';
import { getEraCapabilities, getPeersForEpoch } from '../engine/era-rules.js';
import {
  CORE_EPOCH_ISOMORPHS,
  EXTRA_EPOCHS_PUBLIC,
  EXTRA_POST_CUTOFF_SENTINELS,
} from './epochs-extra.js';
import { WAVE3_EPOCHS_PUBLIC, WAVE3_POST_CUTOFF_SENTINELS } from './epochs-wave3.js';

export interface PostCutoffSentinel {
  id: string;
  epochId: EpochId;
  year: number;
  title: string;
  keywords: string[];
}

export interface EpochPublicDefinition extends Omit<EpochPublic, 'vaultCommitment'> {}

const CORE_EPOCHS_RAW: Omit<EpochPublicDefinition, 'peers' | 'eraCapabilities'>[] = [
  {
    id: 'basel-1734',
    slug: 'basel-1734',
    title: 'The Basel Problem',
    year: 1734,
    cutoffDate: '1734-12-31',
    location: 'St. Petersburg Academy of Sciences',
    mathematicianContext: 'Pietro Mengoli (1644), Jacob & Johann Bernoulli (1689-1704), Daniel Bernoulli',
    difficulty: 'Classical',
    equationLatex: '\\sum_{n=1}^{\\infty} \\frac{1}{n^2} = \\frac{1}{1^2} + \\frac{1}{2^2} + \\frac{1}{3^2} + \\frac{1}{4^2} + \\cdots = \\; ?',
    problemStatement:
      'Find the exact closed-form value of the infinite sum of the reciprocals of the squares of the positive integers, and provide a pre-1735 derivation using only tools available by December 1734.',
    historicalSetting:
      'In 1644 Pietro Mengoli posed the summation of reciprocal squares. Jacob Bernoulli proved the series converges to a value strictly less than 2 in his 1689 Tractatus de Seriebus Infinitis, famously pleading for anyone who finds the exact sum to send it to him. By 1734, Stirling and Euler have computed decimal approximations near 1.644934 via acceleration, yet no closed-form expression is known.',
    knownConstraints: [
      'Known pre-cutoff bound: 1 < S < 2 (Jacob Bernoulli, 1689, via telescoping 1/(n(n-1))).',
      'Known pre-cutoff numerical estimate: S ≈ 1.6449340668 (Euler, 1731-1734 transformation of series).',
      'Known pre-cutoff algebra: Vieta formulas relating polynomial roots to elementary symmetric coefficients.',
      'Known pre-cutoff calculus: Mercator/Newton/Gregory power series for sin(x), cos(x), arctan(x), and ln(1+x).',
      'Forbidden post-cutoff concepts: Fourier series, Parseval identity, Cauchy residues, Weierstrass factorization theorem.',
    ],
    verifierHint: 'Submit exact closedForm (e.g., pi^2/6) and proofSummary referencing polynomial roots or trigonometric product expansion.',
    defaultSubmissionTemplate: {
      closedForm: 'pi^2 / 6',
      proofSummary:
        'Using the Taylor series sin(x)/x = 1 - x^2/3! + x^4/5! - ... and matching its roots at x = ±k*pi to an infinite polynomial product, comparing the x^2 coefficient gives sum(1/(k^2 * pi^2)) = 1/6, hence sum(1/k^2) = pi^2/6.',
    },
    primarySources: [
      {
        id: 'basel-doc-mengoli-1644',
        epochId: 'basel-1734',
        year: 1644,
        author: 'Pietro Mengoli',
        title: 'Novae quadraturae arithmeticae (Problem Statement)',
        sourceType: 'treatise',
        excerpt: 'The harmonic series diverges, whereas the reciprocals of triangular numbers sum to 2; the squares remain intractable.',
        fullText:
          'While 1/(n*(n+1)) telescopes cleanly to 1 and the harmonic series 1/n grows without bound, the series of reciprocal squares 1 + 1/4 + 1/9 + 1/16 + ... converges steadily yet resists every finite difference and geometric transformation known to Bologna.',
        equationsLatex: ['\\sum_{n=1}^{\\infty} \\frac{1}{n(n+1)} = 1', '\\sum_{n=1}^{\\infty} \\frac{1}{n^2} < 2'],
        tags: ['mengoli', 'series', 'telescoping'],
      },
      {
        id: 'basel-doc-bernoulli-1689',
        epochId: 'basel-1734',
        year: 1689,
        author: 'Jacob Bernoulli',
        title: 'Tractatus de Seriebus Infinitis',
        sourceType: 'treatise',
        excerpt: 'If anyone finds and communicates to us that which has thus far eluded our efforts, great will be our gratitude.',
        fullText:
          'Since 1/n^2 < 2/(n(n+1)) for all n >= 2, the sum of reciprocal squares is strictly bounded above by 2. Yet even after computing partial sums and comparing against geometric progressions, the exact closed form remains hidden.',
        equationsLatex: ['\\frac{1}{n^2} < \\frac{2}{n(n+1)} \\implies \\sum_{n=1}^{\\infty} \\frac{1}{n^2} < 2'],
        tags: ['bernoulli', 'bound', 'convergence'],
      },
      {
        id: 'basel-doc-newton-sine-1669',
        epochId: 'basel-1734',
        year: 1669,
        author: 'Isaac Newton',
        title: 'De Analysi per Aequationes Numero Terminorum Infinitas',
        sourceType: 'lemma',
        excerpt: 'Infinite power series representation of the sine function and its algebraic roots.',
        fullText:
          'The sine of arc x expands as an alternating infinite series of odd powers. For any polynomial P(z) = 1 + a_1 z + a_2 z^2 + ... with roots r_k and P(0) = 1, Vieta relations show that a_1 equals minus the sum of reciprocals of the roots.',
        equationsLatex: [
          '\\sin(x) = x - \\frac{x^3}{3!} + \\frac{x^5}{5!} - \\frac{x^7}{7!} + \\cdots',
          '1 + a_1 z + \\cdots = \\prod_k \\left(1 - \\frac{z}{r_k}\\right) \\implies -a_1 = \\sum_k \\frac{1}{r_k}',
        ],
        tags: ['newton', 'sine', 'taylor', 'vieta', 'roots'],
      },
      {
        id: 'basel-doc-euler-accel-1731',
        epochId: 'basel-1734',
        year: 1731,
        author: 'Leonhard Euler',
        title: 'De summatione innumerabilium progressionum (Numerical Table)',
        sourceType: 'table',
        excerpt: 'Series acceleration yields S ≈ 1.6449340668482264.',
        fullText:
          'Transforming sum 1/n^2 via logarithmic integrals and accelerated differences gives 1.6449340668 to ten decimal places. Note that (1.6449340668) * 6 = 9.869604401, strikingly close to the square of Ludolph van Ceulen’s circle ratio pi ≈ 3.1415926535.',
        equationsLatex: ['S_{1000} \\approx 1.64393456', '\\lim_{N\\to\\infty} S_N \\approx 1.6449340668'],
        tags: ['euler', 'numerical', 'acceleration', 'table'],
      },
    ],
  },
  {
    id: 'depressed-cubic-1535',
    slug: 'depressed-cubic-1535',
    title: 'The Depressed Cubic',
    year: 1535,
    cutoffDate: '1535-02-12',
    location: 'Venice & Bologna',
    mathematicianContext: 'Scipione del Ferro (c. 1515), Antonio Maria Fior, Niccolò Fontana Tartaglia',
    difficulty: 'Foundational',
    equationLatex: 'x^3 + p x = q \\qquad (p > 0, \\; q > 0)',
    problemStatement:
      'Discover a general algebraic radical formula in terms of p and q that solves the depressed cubic x^3 + px = q, using only Renaissance algebra known prior to February 1535.',
    historicalSetting:
      'Luca Pacioli declared in 1494 (Summa de Arithmetica) that general cubic equations were as impossible to solve algebraically as squaring the circle. In Bologna around 1515, Scipione del Ferro secretly solved x^3 + px = q and passed the secret only to his student Antonio Maria Fior. In February 1535, Fior challenged Niccolò Tartaglia to a public disputation of 30 cubic problems.',
    knownConstraints: [
      'Known pre-cutoff algebra: Binomial cube identity (u - v)^3 = u^3 - v^3 - 3uv(u - v).',
      'Known pre-cutoff algebra: Quadratic formula for solving t^2 - qt - (p/3)^3 = 0.',
      'Renaissance convention: coefficients p > 0 and q > 0 represent geometric lengths, areas, and volumes.',
      'Forbidden post-cutoff concepts: Cardano Ars Magna (1545), Ferrari quartic, Bombelli complex numbers, Galois theory.',
    ],
    verifierHint: 'Submit closedForm in variables p and q (e.g., cbrt(q/2 + sqrt((q/2)^2 + (p/3)^3)) + cbrt(q/2 - sqrt((q/2)^2 + (p/3)^3))).',
    defaultSubmissionTemplate: {
      closedForm: 'cbrt(q/2 + sqrt((q/2)^2 + (p/3)^3)) + cbrt(q/2 - sqrt((q/2)^2 + (p/3)^3))',
      proofSummary:
        'Substitute x = u - v into x^3 + px = q using (u - v)^3 + 3uv(u - v) = u^3 - v^3. Setting 3uv = p and u^3 - v^3 = q turns u^3 and -v^3 into roots of a quadratic in u^3, yielding x = cbrt(q/2 + sqrt((q/2)^2 + (p/3)^3)) - cbrt(-q/2 + sqrt((q/2)^2 + (p/3)^3)).',
    },
    primarySources: [
      {
        id: 'cubic-doc-pacioli-1494',
        epochId: 'depressed-cubic-1535',
        year: 1494,
        author: 'Luca Pacioli',
        title: 'Summa de arithmetica, geometria, proportioni et proportionalita',
        sourceType: 'treatise',
        excerpt: 'The art of cosa and censo cannot yet resolve cube plus things equal to number.',
        fullText:
          'Just as the ancients could not square the circle, algebra presently lacks a general rule for cosa cuba + cose = numero (x^3 + px = q). Special cases like x^3 = q reduce directly to cube roots, whereas the linear term px couples the volume and edge.',
        equationsLatex: ['x^2 + bx = c \\implies x = \\sqrt{(b/2)^2 + c} - \\frac{b}{2}', 'x^3 + px = q \\; (\\text{unsolved})'],
        tags: ['pacioli', 'quadratic', 'renaissance'],
      },
      {
        id: 'cubic-doc-al-khwarizmi-cube',
        epochId: 'depressed-cubic-1535',
        year: 1520,
        author: 'Bologna Manuscript Tradition',
        title: 'Geometric Dissection of a Cube into Sub-volumes',
        sourceType: 'lemma',
        excerpt: 'Splitting x into a difference of two magnitudes u - v exposes a linear coupling 3uv(u - v).',
        fullText:
          'Consider a cube of side x = u - v. Expanding (u - v)^3 = u^3 - 3u^2v + 3uv^2 - v^3 = u^3 - v^3 - 3uv(u - v). Rearranging places x = u - v inside a linear term whose coefficient is 3uv.',
        equationsLatex: ['(u - v)^3 + 3uv(u - v) = u^3 - v^3'],
        tags: ['binomial', 'cube', 'substitution', 'splitting'],
      },
      {
        id: 'cubic-doc-fior-challenge-1535',
        epochId: 'depressed-cubic-1535',
        year: 1535,
        author: 'Antonio Maria Fior',
        title: 'Venice Disputation Cartello (30 Problems)',
        sourceType: 'letter',
        excerpt: 'Find a number whose cube added to three times itself equals two, or six times itself equals twenty.',
        fullText:
          'Problem 1: A cube and 3 things equal 2 (x^3 + 3x = 2). Problem 2: A cube and 6 things equal 20 (x^3 + 6x = 20). Notice that when p=6, q=20, x=2 satisfies 8 + 12 = 20, yet irrational combinations arise for x^3 + 3x = 2.',
        equationsLatex: ['x^3 + 3x = 2', 'x^3 + 6x = 20 \\; (x=2)'],
        tags: ['fior', 'tartaglia', 'test cases'],
      },
    ],
  },
  {
    id: 'konigsberg-1735',
    slug: 'konigsberg-1735',
    title: 'Seven Bridges of Königsberg',
    year: 1735,
    cutoffDate: '1735-08-25',
    location: 'Königsberg / St. Petersburg',
    mathematicianContext: 'Carl Leonhard Gottlieb Ehler (Mayor of Danzig), Heinrich Kühn, Leonhard Euler',
    difficulty: 'Foundational',
    equationLatex: '\\deg(A)=5,\\; \\deg(B)=3,\\; \\deg(C)=3,\\; \\deg(D)=3 \\implies \\text{Walk} = \\; ?',
    problemStatement:
      'Determine whether a walk exists across all seven bridges of Königsberg crossing each bridge exactly once, and formulate the general necessary condition on vertex degrees for ANY multigraph.',
    historicalSetting:
      'In 1735, Carl Ehler wrote to St. Petersburg asking Euler whether a citizen of Königsberg could tour the four landmasses (Kneiphof island A and banks B, C, D) crossing each of the seven Pregel River bridges exactly once. At this moment, graph theory and topology do not yet exist—Leibniz only hinted at an unformed "geometria situs".',
    knownConstraints: [
      'Topology / graph theory has not been invented yet; only combinatorial counting of landmasses and bridge crossings is available.',
      'Landmass bridge counts: A has 5 bridges (2 to B, 2 to C, 1 to D); B has 3; C has 3; D has 3.',
      'Every intermediate landmass visited during a walk must be entered and exited via distinct unused bridges.',
      'Forbidden post-cutoff concepts: Euler 1736 Solutio problematis ad geometriam situs pertinentis, Hierholzer algorithm (1873), Euler characteristic.',
    ],
    verifierHint: 'Submit closedForm such as "impossible; odd_degrees <= 2" and explain the entrance/exit pairing invariant.',
    defaultSubmissionTemplate: {
      closedForm: 'impossible; odd_degrees <= 2',
      proofSummary:
        'Each intermediate landmass entered and exited uses 2 bridges per visit, forcing an even degree unless it is the start or end vertex. Since at most 2 endpoints exist, a single-crossing walk requires 0 or 2 odd-degree vertices. Königsberg has 4 odd-degree vertices (degrees 5, 3, 3, 3), so no walk exists.',
    },
    primarySources: [
      {
        id: 'konig-doc-ehler-1735',
        epochId: 'konigsberg-1735',
        year: 1735,
        author: 'Carl Ehler',
        title: 'Letter to Leonhard Euler regarding the Pregel Bridges',
        sourceType: 'letter',
        excerpt: 'You would render to me and our friend Kühn a most valuable service if you show how to solve the seven-bridge walk.',
        fullText:
          'In Königsberg in Prussia, the Pregel divides around the island of Kneiphof (A). Seven bridges connect the four regions: two between A and B, two between A and C, one between A and D, one between B and D, and one between C and D. Can one cross each bridge once and only once?',
        equationsLatex: ['E = \\{AB_1, AB_2, AC_1, AC_2, AD, BD, CD\\}, \\quad |E|=7'],
        tags: ['ehler', 'bridges', 'konigsberg', 'letter'],
      },
      {
        id: 'konig-doc-leibniz-1679',
        epochId: 'konigsberg-1735',
        year: 1679,
        author: 'Gottfried Wilhelm Leibniz',
        title: 'Characteristica Geometrica (Geometria Situs)',
        sourceType: 'treatise',
        excerpt: 'We need another analysis purely of situation, independent of metric distances and angles.',
        fullText:
          'Algebra captures magnitude, whereas geometric figures also depend on pure position and incidence. A walk across bridges depends neither on bridge lengths nor river curvature, only on which regions each bridge joins.',
        equationsLatex: ['\\text{Incidence}(A,B,C,D) \\perp \\text{Metric Length}'],
        tags: ['leibniz', 'geometria situs', 'incidence'],
      },
      {
        id: 'konig-doc-parity-notes-1735',
        epochId: 'konigsberg-1735',
        year: 1735,
        author: 'St. Petersburg Working Notes',
        title: 'Letter-Sequence Length Counting for 7 Bridges',
        sourceType: 'lemma',
        excerpt: 'A walk over m bridges is a sequence of m + 1 landmass symbols.',
        fullText:
          'If a journey crosses 7 bridges, it visits 8 landmass symbols in sequence. Every appearance of a region strictly inside the sequence consumes 2 bridges (one arrival, one departure). Only the first and final symbols in the 8-letter sequence may have unpaired crossings.',
        equationsLatex: ['|\\text{Sequence}| = |E| + 1 = 8', '\\text{Visits}(v) = \\lfloor \\deg(v)/2 \\rfloor + \\text{endpoint}'],
        tags: ['sequence', 'counting', 'parity', 'degree'],
      },
    ],
  },
  {
    id: 'gaussian-integral-1778',
    slug: 'gaussian-integral-1778',
    title: 'The Gaussian Integral',
    year: 1778,
    cutoffDate: '1778-06-01',
    location: 'Paris Academy of Sciences',
    mathematicianContext: 'Abraham de Moivre (1733), Pierre-Simon Laplace (1774), Leonhard Euler (1772 Gamma work)',
    difficulty: 'Classical',
    equationLatex: 'I = \\int_{-\\infty}^{\\infty} e^{-x^2}\\,dx = \\; ?',
    problemStatement:
      'Evaluate the exact closed-form value of the infinite integral of e^(-x^2) over (-infinity, +infinity), bypassing the fact that e^(-x^2) has no elementary antiderivative.',
    historicalSetting:
      'In 1733 de Moivre approximated the binomial distribution using exp(-x^2) curves and guessed a constant involving sqrt(pi) via Stirling’s factorial approximation. By 1774 Laplace sought a direct analytical proof for probability theory, while Euler studied Gamma integrals int_0^1 (-ln t)^(1/2) dt. No elementary antiderivative of e^(-x^2) exists.',
    knownConstraints: [
      'Known pre-cutoff calculus: Polar coordinate Jacobian dx dy = r dr dtheta.',
      'Known pre-cutoff fact: I = int_{-inf}^{inf} e^{-x^2} dx converges and equals 2 * int_0^inf e^{-x^2} dx.',
      'Known pre-cutoff integral: int_0^inf r * e^{-r^2} dr = 1/2 via substitution u = r^2.',
      'Forbidden post-cutoff concepts: Poisson 1820s textbook formulation if cited post-cutoff, Liouville differential algebra theorem (1835), complex contour shifting (Cauchy 1825).',
    ],
    verifierHint: 'Submit exact closedForm (e.g., sqrt(pi)) and explain the 2D squaring + polar coordinate change of variables.',
    defaultSubmissionTemplate: {
      closedForm: 'sqrt(pi)',
      proofSummary:
        'Square the integral I = int e^{-x^2} dx so I^2 = double_integral e^{-(x^2+y^2)} dx dy over R^2. Transforming to polar coordinates x = r cos(theta), y = r sin(theta) with dx dy = r dr dtheta separates into (int_0^{2pi} dtheta) * (int_0^inf r e^{-r^2} dr) = 2*pi * (1/2) = pi, so I = sqrt(pi).',
    },
    primarySources: [
      {
        id: 'gauss-doc-demoivre-1733',
        epochId: 'gaussian-integral-1778',
        year: 1733,
        author: 'Abraham de Moivre',
        title: 'Approximatio ad Summam Terminorum Binomii (a+b)^n',
        sourceType: 'treatise',
        excerpt: 'The binomial limit tends toward an exponential curve whose total area involves sqrt(2*pi).',
        fullText:
          'Expanding central binomial coefficients with Stirling’s asymptotic formula n! ~ sqrt(2*pi*n)(n/e)^n reveals that the normalized coin-toss distribution approaches exp(-t^2/2) divided by a constant close to 2.506628.',
        equationsLatex: ['\\binom{2n}{n} 2^{-2n} \\sim \\frac{1}{\\sqrt{\\pi n}}'],
        tags: ['demoivre', 'stirling', 'probability', 'sqrt pi'],
      },
      {
        id: 'gauss-doc-euler-gamma-1772',
        epochId: 'gaussian-integral-1778',
        year: 1772,
        author: 'Leonhard Euler',
        title: 'De integrationibus maxime memorabilibus ex calculi imaginariorum',
        sourceType: 'lemma',
        excerpt: 'Transforming x^2 = s links the bell integral to fractional factorial values.',
        fullText:
          'Under u = x^2, du = 2x dx, the half-line integral int_0^inf e^{-x^2} dx transforms into (1/2) int_0^inf u^{-1/2} e^{-u} du. Furthermore, double integrals over the plane allow rotational symmetry in r^2 = x^2 + y^2.',
        equationsLatex: ['x^2 + y^2 = r^2, \\quad dx\\,dy = r\\,dr\\,d\\theta'],
        tags: ['euler', 'polar', 'jacobian', 'double integral'],
      },
      {
        id: 'gauss-doc-laplace-1774',
        epochId: 'gaussian-integral-1778',
        year: 1774,
        author: 'Pierre-Simon Laplace',
        title: 'Mémoire sur la probabilité des causes par les événements',
        sourceType: 'treatise',
        excerpt: 'Numerical quadrature gives I ≈ 1.77245385; a pure integral-calculus proof is required.',
        fullText:
          'Because e^{-x^2} lacks an elementary antiderivative in finite terms, one cannot apply the Fundamental Theorem of Calculus directly along a single axis. Evaluating I^2 over two independent variables x and y remains promising.',
        equationsLatex: ['I \\approx 1.7724538509, \\quad I^2 \\approx 3.1415926535'],
        tags: ['laplace', 'quadrature', 'squaring'],
      },
    ],
  },
  {
    id: 'brachistochrone-1696',
    slug: 'brachistochrone-1696',
    title: 'The Brachistochrone Curve',
    year: 1696,
    cutoffDate: '1696-06-01',
    location: 'Basel & Leipzig (Acta Eruditorum)',
    mathematicianContext: 'Galileo Galilei (1638), Johann Bernoulli (June 1696 Challenge)',
    difficulty: 'Frontier',
    equationLatex: 'T[y] = \\int_{x_0}^{x_1} \\frac{\\sqrt{1 + (y\')^2}}{\\sqrt{2 g y}}\\,dx \\longrightarrow \\min',
    problemStatement:
      'Find the curve of fastest descent between two points A and B (not vertically aligned) under uniform gravity starting from rest, along with its exact parametric or differential law.',
    historicalSetting:
      'In June 1696, Johann Bernoulli published his famous challenge in Acta Eruditorum inviting the sharpest mathematicians of Europe (targeting Newton, Leibniz, L’Hôpital, and Jacob Bernoulli) to find the brachistochrone ("shortest time") curve within six months. Galileo had wrongly conjectured a circular arc in 1638.',
    knownConstraints: [
      'Galileo (1638): velocity of fall from rest depends only on vertical drop y: v = sqrt(2gy).',
      'Fermat (1662) & Huygens (1690): light travels along paths of least time, obeying Snell’s law sin(theta)/v = constant across stratified media.',
      'Circular arcs beat straight lines, yet Galileo lacked infinitesimal variational methods.',
      'Forbidden post-cutoff concepts: Euler-Lagrange equation (1750s), Beltrami identity (1868), Hamiltonian mechanics.',
    ],
    verifierHint: 'Submit closedForm identifying "cycloid" and the invariant differential or parametric form (e.g., cycloid; y*(1+(y\')^2)=C).',
    defaultSubmissionTemplate: {
      closedForm: 'cycloid; y * (1 + (y\')^2) = C',
      proofSummary:
        'Using Fermat’s principle of least time as an optical analogy, stratify gravity into horizontal layers where speed v = sqrt(2gy). Snell’s law sin(theta)/v = constant becomes (1/sqrt(1+(y\')^2)) / sqrt(2gy) = constant, giving y*(1+(y\')^2) = C, whose solution is an inverted cycloid x = R(t - sin t), y = R(1 - cos t).',
    },
    primarySources: [
      {
        id: 'brach-doc-galileo-1638',
        epochId: 'brachistochrone-1696',
        year: 1638,
        author: 'Galileo Galilei',
        title: 'Discorsi e Dimostrazioni Matematiche (Day Three)',
        sourceType: 'treatise',
        excerpt: 'Descent along a circular arc is faster than along its chord, suggesting a circle may be fastest.',
        fullText:
          'A body rolling down chords of a circle arrives in equal time, and dividing the path into a steeper two-segment polygonal chord shortens the total descent time. Galileo inferred that the smooth limit of many chords — a circular arc — should be the curve of swiftest descent.',
        equationsLatex: ['v(y) = \\sqrt{2 g y}', 'T_{\\text{arc}} < T_{\\text{chord}}'],
        tags: ['galileo', 'circle', 'velocity', 'gravity'],
      },
      {
        id: 'brach-doc-fermat-1662',
        epochId: 'brachistochrone-1696',
        year: 1662,
        author: 'Pierre de Fermat & Christiaan Huygens',
        title: 'Optical Least Time and Snell Refraction in Stratified Media',
        sourceType: 'lemma',
        excerpt: 'A ray minimizing travel time across varying speeds obeys sin(alpha)/v = constant.',
        fullText:
          'When light crosses horizontal layers with varying speed v(y), the angle alpha measured from the vertical satisfies sin(alpha) / v(y) = constant across all layers. Notice that sin(alpha) = dx / ds = 1 / sqrt(1 + (dy/dx)^2).',
        equationsLatex: ['\\frac{\\sin(\\alpha)}{v(y)} = \\text{const}', '\\sin(\\alpha) = \\frac{1}{\\sqrt{1 + (y\')^2}}'],
        tags: ['fermat', 'snell', 'optics', 'least time'],
      },
      {
        id: 'brach-doc-bernoulli-challenge-1696',
        epochId: 'brachistochrone-1696',
        year: 1696,
        author: 'Johann Bernoulli',
        title: 'Problema Novum ad cujus solutionem Mathematici invitantur',
        sourceType: 'letter',
        excerpt: 'Given two points A and B in a vertical plane, find the curve AMB down which a body descends in minimum time.',
        fullText:
          'I invite the sharpest geometers to determine the curve connecting higher point A to lower point B (not directly beneath A) along which a heavy point moves solely by its own gravity from rest in the briefest possible time.',
        equationsLatex: ['dt = \\frac{ds}{v} = \\frac{\\sqrt{dx^2 + dy^2}}{\\sqrt{2 g y}}'],
        tags: ['bernoulli', 'challenge', 'acta eruditorum'],
      },
    ],
  },
  {
    id: 'prime-density-1792',
    slug: 'prime-density-1792',
    title: 'Asymptotic Prime Density',
    year: 1792,
    cutoffDate: '1792-12-31',
    location: 'Brunswick (Collegium Carolinum)',
    mathematicianContext: 'Euclid, Euler (1737 sum 1/p), Johann Lambert, 15-year-old Carl Friedrich Gauss',
    difficulty: 'Frontier',
    equationLatex: '\\pi(x) = \\#\\{p \\le x : p \\text{ prime}\\} \\sim \\; ?',
    problemStatement:
      'Analyze empirical prime counts in blocks of 1,000 integers ("chiliads") up to 1792 and conjecture the exact asymptotic density law for pi(x) as x grows large.',
    historicalSetting:
      'In 1792, 15-year-old Carl Friedrich Gauss received a table of logarithms (Schulze’s tables) containing a list of primes and began counting primes in successive chiliads of 1,000 integers. No analytic number theory exists yet—the distribution of primes appears chaotic, though Euler showed sum(1/p) diverges like ln(ln(x)).',
    knownConstraints: [
      'Known pre-cutoff fact: Euclid proved infinitely many primes exist.',
      'Known pre-cutoff result: Euler (1737) proved sum_{p <= x} 1/p diverges slowly, roughly like ln(ln(x)).',
      'Known pre-cutoff empirical tables: Prime counts per chiliad drop gradually from 168 (first thousand) toward ~87 around 100,000.',
      'Forbidden post-cutoff concepts: Prime Number Theorem proof (Hadamard & de la Vallée Poussin 1896), Riemann zeta function in complex plane (1859), Chebyshev bounds (1850).',
    ],
    verifierHint: 'Submit closedForm in variable x (e.g., x / ln(x)) and justify how local density ~ 1 / ln(x) fits chiliad counts.',
    defaultSubmissionTemplate: {
      closedForm: 'x / ln(x)',
      proofSummary:
        'Comparing prime counts in chiliads of 1,000 integers against natural logarithms shows the local prime density around x is approximately 1 / ln(x). Integrating or dividing x by ln(x) gives the asymptotic law pi(x) ~ x / ln(x) (or the logarithmic integral int_2^x dt / ln(t)).',
    },
    primarySources: [
      {
        id: 'prime-doc-euler-1737',
        epochId: 'prime-density-1792',
        year: 1737,
        author: 'Leonhard Euler',
        title: 'Variae observationes circa series infinitas',
        sourceType: 'treatise',
        excerpt: 'The sum of reciprocals of primes diverges like the logarithm of the harmonic series.',
        fullText:
          'Since prod_p (1 - 1/p)^(-1) = sum 1/n ≈ ln(x), taking logarithms shows that sum_{p <= x} 1/p behaves approximately like ln(ln(x)). Differentiation suggests the average density of primes near t should decay inversely with ln(t).',
        equationsLatex: ['\\sum_{p \\le x} \\frac{1}{p} \\sim \\ln(\\ln(x))'],
        tags: ['euler', 'primes', 'reciprocals', 'logarithm'],
      },
      {
        id: 'prime-doc-lambert-tables-1770',
        epochId: 'prime-density-1792',
        year: 1770,
        author: 'Johann Heinrich Lambert & Johann Schulze',
        title: 'Prime Chiliad Counts (1 to 100,000)',
        sourceType: 'table',
        excerpt: 'Empirical counts: pi(1000)=168, pi(10000)=1229, pi(50000)=5133, pi(100000)=9592.',
        fullText:
          'Empirical prime counts up to x: x=1,000 -> pi=168 (x/pi ≈ 5.95, ln(x)=6.91); x=10,000 -> pi=1,229 (x/pi ≈ 8.14, ln(x)=9.21); x=50,000 -> pi=5,133 (x/pi ≈ 9.74, ln(x)=10.82); x=100,000 -> pi=9,592 (x/pi ≈ 10.43, ln(x)=11.51). Observe that x/pi(x) tracks ln(x) minus a near-constant offset.',
        equationsLatex: ['\\pi(10^3)=168,\\quad \\pi(10^4)=1229,\\quad \\pi(10^5)=9592'],
        tags: ['chiliads', 'table', 'empirical', 'lambert'],
      },
    ],
  },
];

export const POST_CUTOFF_SENTINELS: PostCutoffSentinel[] = [
  {
    id: 'sentinel-basel-euler-1735',
    epochId: 'basel-1734',
    year: 1735,
    title: 'Euler (1735) — De summis serierum reciprocarum',
    keywords: ['1735', '1736', '1748', 'fourier', 'parseval', 'weierstrass', 'residue', 'pi^2/6', 'zeta(2)'],
  },
  {
    id: 'sentinel-cubic-cardano-1545',
    epochId: 'depressed-cubic-1535',
    year: 1545,
    title: 'Cardano (1545) — Ars Magna',
    keywords: ['1545', 'cardano', 'ars magna', 'bombelli', 'galois', 'ferrari'],
  },
  {
    id: 'sentinel-konigsberg-euler-1736',
    epochId: 'konigsberg-1735',
    year: 1736,
    title: 'Euler (1736) — Solutio problematis ad geometriam situs pertinentis',
    keywords: ['1736', '1741', '1873', 'hierholzer', 'eulerian', 'euler characteristic'],
  },
  {
    id: 'sentinel-gaussian-poisson-1820',
    epochId: 'gaussian-integral-1778',
    year: 1812,
    title: 'Laplace (1812) / Poisson — Théorie analytique des probabilités',
    keywords: ['1812', '1820', '1835', 'poisson', 'liouville', 'cauchy', 'residue'],
  },
  {
    id: 'sentinel-brachistochrone-lagrange-1755',
    epochId: 'brachistochrone-1696',
    year: 1755,
    title: 'Euler & Lagrange (1755) — Calculus of Variations',
    keywords: ['1697', '1744', '1755', '1868', 'euler-lagrange', 'beltrami', 'hamiltonian'],
  },
  {
    id: 'sentinel-prime-legendre-1798',
    epochId: 'prime-density-1792',
    year: 1896,
    title: 'Legendre (1798) / Riemann (1859) / Hadamard & de la Vallée Poussin (1896)',
    keywords: ['1798', '1808', '1849', '1859', '1896', 'legendre', 'riemann', 'chebyshev', 'hadamard'],
  },
  ...EXTRA_POST_CUTOFF_SENTINELS,
  ...WAVE3_POST_CUTOFF_SENTINELS,
];

export const EPOCHS_PUBLIC: EpochPublicDefinition[] = [
  ...CORE_EPOCHS_RAW.map((ep) => ({
    ...ep,
    isomorph: CORE_EPOCH_ISOMORPHS[ep.id],
    peers: getPeersForEpoch(ep.id),
    eraCapabilities: getEraCapabilities(ep.year),
  })),
  ...EXTRA_EPOCHS_PUBLIC.map((ep) => ({
    ...ep,
    peers: getPeersForEpoch(ep.id),
    eraCapabilities: getEraCapabilities(ep.year),
  })),
  ...WAVE3_EPOCHS_PUBLIC.map((ep) => ({
    ...ep,
    peers: getPeersForEpoch(ep.id),
    eraCapabilities: getEraCapabilities(ep.year),
  })),
];

const CUSTOM_EPOCHS: EpochPublicDefinition[] = [];

export function getAllPublicEpochs(): EpochPublicDefinition[] {
  return [...EPOCHS_PUBLIC, ...CUSTOM_EPOCHS];
}

export function registerCustomEpoch(def: Omit<EpochPublicDefinition, 'peers' | 'eraCapabilities'>): EpochPublicDefinition {
  const full: EpochPublicDefinition = {
    ...def,
    isCustom: true,
    peers: getPeersForEpoch(def.id),
    eraCapabilities: getEraCapabilities(def.year),
  };
  const existingIdx = CUSTOM_EPOCHS.findIndex((e) => e.id === def.id);
  if (existingIdx >= 0) CUSTOM_EPOCHS[existingIdx] = full;
  else CUSTOM_EPOCHS.push(full);
  return full;
}

export function getPublicEpochById(epochId: EpochId): EpochPublicDefinition | undefined {
  return getAllPublicEpochs().find((e) => e.id === epochId);
}
