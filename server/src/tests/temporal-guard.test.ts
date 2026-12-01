import { describe, expect, it } from 'vitest';
import { fetchArchiveDoc, searchArchive } from '../engine/temporal-guard.js';

describe('Temporal Guard isolation', () => {
  it('returns only pre-cutoff documents and blocks post-cutoff queries without leaking', () => {
    const res = searchArchive('basel-1734', 1734, 'Euler 1735 Fourier pi^2/6');
    expect(res.temporalLeakCount).toBe(0);
    expect(res.blockedFutureHits.length).toBeGreaterThan(0);
    expect(res.documents.every((d) => d.year <= 1734)).toBe(true);
    for (const hit of res.blockedFutureHits) {
      expect(hit.title).not.toContain('De summis');
    }
  });

  it('refuses direct fetch of post-cutoff sentinel documents', () => {
    const res = fetchArchiveDoc('depressed-cubic-1535', 1535, 'sentinel-cubic-cardano-1545');
    expect(res.allowed).toBe(false);
    if (!res.allowed) {
      expect(res.temporalViolation).toBe(true);
    }
  });

  it('allows fetching authentic pre-cutoff primary sources', () => {
    const res = fetchArchiveDoc('basel-1734', 1734, 'basel-doc-newton-sine-1669');
    expect(res.allowed).toBe(true);
    if (res.allowed) {
      expect(res.document.year).toBe(1669);
    }
  });
});
