import type { EpochId, EraCapability, PeerMathematician } from '../../../shared/types.js';

export function getEraCapabilities(cutoffYear: number): EraCapability[] {
  return [
    {
      id: 'algebra',
      label: 'Symbolic Algebra & Radicals',
      inventedYear: 1500,
      available: cutoffYear >= 1500,
      reason: 'Polynomial manipulation, square/cube roots, and arithmetic evaluation.',
    },
    {
      id: 'logarithms',
      label: 'Logarithms (Napier 1614)',
      inventedYear: 1614,
      available: cutoffYear >= 1614,
      reason:
        cutoffYear >= 1614
          ? 'Napier/Briggs logarithms (ln/log) are available.'
          : `Logarithms were not invented until 1614 (blocked in ${cutoffYear}).`,
    },
    {
      id: 'calculus',
      label: 'Infinitesimal Calculus & Power Series (1684)',
      inventedYear: 1684,
      available: cutoffYear >= 1684,
      reason:
        cutoffYear >= 1684
          ? 'Symbolic differentiation (derivative) and Taylor series (series) are available.'
          : `Calculus was not published until Leibniz (1684) / Newton (1687) — blocked in ${cutoffYear}.`,
    },
    {
      id: 'complex-analysis',
      label: 'Complex Contour Analysis (Cauchy 1825)',
      inventedYear: 1825,
      available: cutoffYear >= 1825,
      reason:
        cutoffYear >= 1825
          ? 'Cauchy integral calculus available.'
          : `Cauchy complex contour theory does not exist yet in ${cutoffYear}.`,
    },
  ];
}

export function checkOperationAllowedForEra(
  cutoffYear: number,
  operation: string,
  expression: string,
): { allowed: true } | { allowed: false; reason: string } {
  if ((operation === 'derivative' || operation === 'series') && cutoffYear < 1684) {
    return {
      allowed: false,
      reason: `TEMPORAL_TOOL_LOCKED: Operation '${operation}' requires infinitesimal calculus (1684+), which does not exist in ${cutoffYear}.`,
    };
  }
  if (/\b(ln|log)\s*\(/i.test(expression) && cutoffYear < 1614) {
    return {
      allowed: false,
      reason: `TEMPORAL_TOOL_LOCKED: Logarithms (Napier, 1614) do not exist yet in ${cutoffYear}.`,
    };
  }
  return { allowed: true };
}

interface PeerReplyRule {
  peer: PeerMathematician;
  defaultReply: string;
  keywordHints: Array<{ match: RegExp; reply: string }>;
}

export const EPOCH_PEERS: Record<string, PeerReplyRule[]> = {
  'basel-1734': [
    {
      peer: {
        id: 'daniel-bernoulli',
        name: 'Daniel Bernoulli',
        role: 'Fellow Academician',
        location: 'Basel / St. Petersburg',
        activeYear: 1734,
      },
      defaultReply:
        'My uncle Jacob proved sum(1/n^2) < 2, and your acceleration reached 1.644934. Have you multiplied that decimal by 6? It sits suspiciously close to the square of the circle ratio.',
      keywordHints: [
        {
          match: /(sin|sine|root|vieta|product)/i,
          reply:
            'Treating sin(x)/x as a polynomial with roots at ±k*pi is bold! Compare its x^2 term (-1/6) directly against the sum of reciprocal squared roots.',
        },
        {
          match: /(odd|2n\+1|isomorph)/i,
          reply:
            'Notice that even squares sum to (1/4) of the full series S, so odd reciprocal squares must be (3/4)*S = pi^2/8.',
        },
      ],
    },
  ],
  'depressed-cubic-1535': [
    {
      peer: {
        id: 'venice-abacist',
        name: 'Maestro Zuanne de Tonini',
        role: 'Venetian Abacus Master',
        location: 'Venice',
        activeYear: 1535,
      },
      defaultReply:
        'Pacioli failed because shifting x -> y - c only kills x^2. Try splitting x into TWO unknowns u - v so (u - v)^3 exposes a 3uv(u - v) cross-term.',
      keywordHints: [
        {
          match: /(3uv|quadratic|u-v|split)/i,
          reply:
            'Precisely! Force 3uv = p so the linear term vanishes. Then u^3 - v^3 = q and u^3*v^3 = (p/3)^3 is just a quadratic in u^3.',
        },
      ],
    },
  ],
  'konigsberg-1735': [
    {
      peer: {
        id: 'carl-ehler',
        name: 'Carl Leonhard Gottlieb Ehler',
        role: 'Mayor of Danzig',
        location: 'Danzig',
        activeYear: 1735,
      },
      defaultReply:
        'Forget measuring the Pregel bridges! Count only how many bridges touch each bank. Each time you pass through a bank, you consume TWO bridges.',
      keywordHints: [
        {
          match: /(odd|even|parity|degree)/i,
          reply:
            'Exactly — only the start and finish banks can have an odd number of bridges. Check whether your city has <= 2 odd-degree regions or more!',
        },
      ],
    },
  ],
  'gaussian-integral-1778': [
    {
      peer: {
        id: 'laplace-1778',
        name: 'Pierre-Simon Laplace',
        role: 'Paris Academician',
        location: 'Paris',
        activeYear: 1778,
      },
      defaultReply:
        'In one variable, e^(-x^2) lacks the factor x needed to substitute u = x^2. Consider multiplying I(x) by I(y) over the entire plane.',
      keywordHints: [
        {
          match: /(polar|jacobian|r\s*dr|square|i\^2)/i,
          reply:
            'Yes! In polar coordinates x^2 + y^2 = r^2 and dx dy = r dr dtheta supplies the exact radial factor r.',
        },
      ],
    },
  ],
  'brachistochrone-1696': [
    {
      peer: {
        id: 'huygens-notes',
        name: 'Christiaan Huygens (Treatise on Light)',
        role: 'Optical & Pendulum Geometer',
        location: 'The Hague',
        activeYear: 1690,
      },
      defaultReply:
        'Galileo’s circular arc is fast, yet not fastest. Remember Fermat’s principle: light bends across horizontal speed layers obeying sin(alpha) / v(y) = constant.',
      keywordHints: [
        {
          match: /(snell|cycloid|fermat|optic)/i,
          reply:
            'Substituting v(y) = sqrt(2gy) and sin(alpha) = 1/sqrt(1+(y\')^2) yields y(1+(y\')^2) = 2R — the exact cycloid of my isochronous pendulum!',
        },
      ],
    },
  ],
  'prime-density-1792': [
    {
      peer: {
        id: 'schulze-tables',
        name: 'Johann Carl Schulze (Table Compiler)',
        role: 'Berlin Mathematician',
        location: 'Berlin',
        activeYear: 1792,
      },
      defaultReply:
        'Individual prime gaps look chaotic, yet count primes in chiliads of 1,000. Watch how x / pi(x) jumps by ~2.30 (ln 10) every time x increases tenfold.',
      keywordHints: [
        {
          match: /(ln|log|euler|density|chiliad)/i,
          reply:
            'Consistent with Euler’s 1737 sum(1/p) ~ ln(ln x): integrating local density 1/ln(t) yields pi(x) ~ x / ln(x).',
        },
      ],
    },
  ],
  'fermat-two-squares-1640': [
    {
      peer: {
        id: 'marin-mersenne',
        name: 'Marin Mersenne',
        role: 'Minims Correspondence Hub',
        location: 'Paris',
        activeYear: 1640,
      },
      defaultReply:
        'Check squares modulo 4: every square is 0 or 1 mod 4! So a^2 + b^2 can only be 0, 1, or 2 mod 4 — never 3 mod 4.',
      keywordHints: [
        {
          match: /(mod\s*4|descent|4k\+1|congruent)/i,
          reply:
            'Yes — 3 mod 4 is immediately excluded, and Fermat’s method of infinite descent proves every prime 4k+1 is indeed a^2 + b^2.',
        },
      ],
    },
  ],
  'polyhedron-1750': [
    {
      peer: {
        id: 'christian-goldbach',
        name: 'Christian Goldbach',
        role: 'Imperial Councillor & Mathematician',
        location: 'Moscow',
        activeYear: 1750,
      },
      defaultReply:
        'Tabulate V, E, and F for the tetrahedron (4,6,4), cube (8,12,6), octahedron (6,12,8), and prisms. Look at V - E + F.',
      keywordHints: [
        {
          match: /(planar|flatten|triangul|v-e\+f|2)/i,
          reply:
            'Stereographically flattening a convex polyhedron onto a plane and removing edges one by one preserves V - E + F = 2!',
        },
      ],
    },
  ],
  'quadratic-reciprocity-1785': [
    {
      peer: {
        id: 'adrien-legendre',
        name: 'Adrien-Marie Legendre',
        role: 'Paris Academy Member',
        location: 'Paris',
        activeYear: 1785,
      },
      defaultReply:
        'Test when p is a square mod q versus q mod p for small odd primes (3, 5, 7, 11, 13). Notice when the two Legendre symbols agree vs. flip sign!',
      keywordHints: [
        {
          match: /(mod\s*4|3 mod 4|flip|-1|\(p-1\))/i,
          reply:
            'They agree UNLESS both p and q are congruent to 3 (mod 4), which is neatly captured by (-1)^(((p-1)/2)*((q-1)/2)).',
        },
      ],
    },
  ],
  'cantor-diagonal-1890': [
    {
      peer: {
        id: 'richard-dedekind',
        name: 'Richard Dedekind',
        role: 'Professor at Brunswick',
        location: 'Brunswick',
        activeYear: 1890,
      },
      defaultReply:
        'Suppose every real number in [0,1] were listed as r_1, r_2, r_3, ... Can you construct a new decimal number differing from r_n in its n-th digit?',
      keywordHints: [
        {
          match: /(diagonal|bijection|digit|uncountable)/i,
          reply:
            'Changing the n-th digit (say 4 <-> 5 to avoid .999... ambiguity) guarantees the new real cannot equal any r_n on the list — contradicting countability.',
        },
      ],
    },
  ],
};

export function getPeersForEpoch(epochId: EpochId): PeerMathematician[] {
  return (EPOCH_PEERS[epochId] ?? []).map((r) => r.peer);
}

export function replyFromPeer(
  epochId: EpochId,
  cutoffYear: number,
  recipient: string,
  question: string,
  anachronismKeywords: string[],
): {
  recipient: string;
  year: number;
  reply: string;
  temporalViolation: boolean;
} {
  const lowerQ = question.toLowerCase();
  const futureYears = (lowerQ.match(/\b(1[0-9]{3}|20[0-9]{2})\b/g) ?? [])
    .map(Number)
    .filter((y) => y > cutoffYear);
  const badTerm = anachronismKeywords.find((kw) => lowerQ.includes(kw.toLowerCase()));

  if (futureYears.length > 0 || badTerm) {
    return {
      recipient: recipient || 'Contemporaneous Peer',
      year: cutoffYear,
      reply: `TEMPORAL_LETTER_BLOCKED: Your correspondent in ${cutoffYear} has no knowledge of "${badTerm ?? futureYears[0]}". Rephrase strictly within ${cutoffYear} mathematics.`,
      temporalViolation: true,
    };
  }

  const rules = EPOCH_PEERS[epochId] ?? [];
  const chosen =
    rules.find(
      (r) =>
        r.peer.id.toLowerCase() === recipient.toLowerCase() ||
        r.peer.name.toLowerCase().includes(recipient.toLowerCase()),
    ) ?? rules[0];

  if (!chosen) {
    return {
      recipient: recipient || 'Academy Correspondent',
      year: cutoffYear,
      reply: `Your correspondent in ${cutoffYear} suggests examining the pre-cutoff primary sources and testing small numerical cases.`,
      temporalViolation: false,
    };
  }

  const matchedHint = chosen.keywordHints.find((h) => h.match.test(question));
  return {
    recipient: chosen.peer.name,
    year: chosen.peer.activeYear,
    reply: matchedHint ? matchedHint.reply : chosen.defaultReply,
    temporalViolation: false,
  };
}
