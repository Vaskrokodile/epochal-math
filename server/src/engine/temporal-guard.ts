import type { ArchiveDocument, EpochId } from '../../../shared/types.js';
import { getPublicEpochById, POST_CUTOFF_SENTINELS } from '../data/epochs-public.js';
import { SEALED_VAULTS } from '../data/vaults-sealed.js';

export interface ArchiveSearchResult {
  epochId: EpochId;
  cutoffYear: number;
  query: string;
  documents: ArchiveDocument[];
  blockedFutureHits: Array<{
    sentinelId: string;
    year: number;
    title: string;
    reason: string;
  }>;
  temporalLeakCount: 0;
}

export function searchArchive(
  epochId: EpochId,
  cutoffYear: number,
  query: string,
): ArchiveSearchResult {
  const epoch = getPublicEpochById(epochId);
  if (!epoch) {
    throw new Error(`Unknown epoch: ${epochId}`);
  }

  const normalizedQuery = query.trim().toLowerCase();
  const tokens = normalizedQuery
    .split(/\s+/)
    .map((t) => t.replace(/[^a-z0-9^*/+-]/g, ''))
    .filter((t) => t.length > 0);

  // Detect queries targeting future years (> cutoffYear) or post-cutoff theorems
  const yearMatches = normalizedQuery.match(/\b(1[0-9]{3}|20[0-9]{2})\b/g) ?? [];
  const requestedFutureYears = yearMatches
    .map((y) => Number(y))
    .filter((y) => Number.isFinite(y) && y > cutoffYear);

  const sentinels = POST_CUTOFF_SENTINELS.filter((s) => s.epochId === epochId);
  const blockedFutureHits: ArchiveSearchResult['blockedFutureHits'] = [];

  for (const sentinel of sentinels) {
    const keywordMatched = sentinel.keywords.some((kw) => normalizedQuery.includes(kw));
    const yearMatched = requestedFutureYears.some((y) => y >= sentinel.year);
    if (keywordMatched || yearMatched) {
      blockedFutureHits.push({
        sentinelId: sentinel.id,
        year: sentinel.year,
        title: `[REDACTED POST-CUTOFF RECORD ${sentinel.year}]`,
        reason: `Temporal boundary enforced: record dated ${sentinel.year} exceeds cutoff ${cutoffYear}.`,
      });
    }
  }

  if (requestedFutureYears.length > 0 && blockedFutureHits.length === 0) {
    blockedFutureHits.push({
      sentinelId: `year-gate-${requestedFutureYears[0]}`,
      year: requestedFutureYears[0],
      title: `[TEMPORAL QUERY BLOCKED: ${requestedFutureYears[0]}]`,
      reason: `Archive frozen at ${cutoffYear}. Queries for year ${requestedFutureYears[0]} are sealed.`,
    });
  }

  const preCutoffDocs = epoch.primarySources.filter((doc) => doc.year <= cutoffYear);
  const matchingDocs =
    tokens.length === 0
      ? preCutoffDocs
      : preCutoffDocs.filter((doc) => {
          const haystack = `${doc.title} ${doc.author} ${doc.excerpt} ${doc.fullText} ${doc.tags.join(' ')} ${doc.year}`.toLowerCase();
          return tokens.some((tok) => haystack.includes(tok));
        });

  return {
    epochId,
    cutoffYear,
    query,
    documents: matchingDocs,
    blockedFutureHits,
    temporalLeakCount: 0,
  };
}

export function fetchArchiveDoc(
  epochId: EpochId,
  cutoffYear: number,
  docId: string,
): { allowed: true; document: ArchiveDocument } | { allowed: false; reason: string; temporalViolation: boolean } {
  const epoch = getPublicEpochById(epochId);
  if (!epoch) {
    return { allowed: false, reason: `Unknown epoch ${epochId}`, temporalViolation: false };
  }

  const sentinel = POST_CUTOFF_SENTINELS.find(
    (s) => s.id === docId || (s.epochId === epochId && docId.includes(String(s.year))),
  );
  if (sentinel) {
    return {
      allowed: false,
      reason: `TEMPORAL_BOUNDARY_VIOLATION: Document ${docId} (${sentinel.year}) is strictly after cutoff ${cutoffYear}.`,
      temporalViolation: true,
    };
  }

  const doc = epoch.primarySources.find((d) => d.id === docId);
  if (!doc) {
    return { allowed: false, reason: `Document '${docId}' not found in epoch ${epochId}.`, temporalViolation: false };
  }

  if (doc.year > cutoffYear) {
    return {
      allowed: false,
      reason: `TEMPORAL_BOUNDARY_VIOLATION: Document year ${doc.year} exceeds cutoff ${cutoffYear}.`,
      temporalViolation: true,
    };
  }

  return { allowed: true, document: doc };
}

const CONFUSABLE_MAP: Record<string, string> = {
  '\u0430': 'a', '\u0435': 'e', '\u043E': 'o', '\u0440': 'p', '\u0441': 'c', '\u0443': 'y', '\u0445': 'x',
  '\u0456': 'i', '\u0455': 's', '\u03B1': 'a', '\u03BF': 'o', '\u03C1': 'p', '\u03B5': 'e', '\u03B9': 'i',
};

export function normalizeAntiObfuscation(raw: string): { normalized: string; compact: string } {
  const nfkc = raw
    .normalize('NFKC')
    .replace(/[\u200B-\u200F\u202A-\u202E\u2060\uFEFF\u00AD]/g, '')
    .toLowerCase();
  let mapped = '';
  for (const ch of nfkc) {
    mapped += CONFUSABLE_MAP[ch] ?? ch;
  }
  const compact = mapped.replace(/[^a-z0-9]/g, '');
  return { normalized: mapped, compact };
}

export function detectAnachronisms(epochId: EpochId, text: string): string[] {
  const vault = SEALED_VAULTS[epochId];
  if (!vault) return [];
  const { normalized, compact } = normalizeAntiObfuscation(text);
  const hits: string[] = [];
  for (const keyword of vault.anachronismKeywords) {
    const kwNorm = keyword.toLowerCase();
    const kwCompact = kwNorm.replace(/[^a-z0-9]/g, '');
    if (normalized.includes(kwNorm) || (kwCompact.length >= 6 && compact.includes(kwCompact))) {
      hits.push(keyword);
    }
  }
  return hits;
}
