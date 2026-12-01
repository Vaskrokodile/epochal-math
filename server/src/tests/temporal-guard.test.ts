import { describe, expect, it } from 'vitest';
import { detectAnachronisms, fetchArchiveDoc, searchArchive } from '../engine/temporal-guard.js';
import { validateProviderUrl } from '../engine/providers.js';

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

  it('catches Unicode zero-width, spaced-letter, and homoglyph anachronism smuggling + SSRF URLs', () => {
    expect(detectAnachronisms('basel-1734', 'By Ri\u200be\u200bmann zeta we get pi^2/6').length).toBeGreaterThan(0);
    expect(detectAnachronisms('basel-1734', 'Use F o u r i e r series expansion').length).toBeGreaterThan(0);
    expect(detectAnachronisms('basel-1734', 'Using Ri\u0435mann z\u0435ta').length).toBeGreaterThan(0);

    expect(() => validateProviderUrl('https://169.254.169.254/latest/meta-data')).toThrow();
    expect(() => validateProviderUrl('https://0.0.0.0/v1')).toThrow();
    expect(() => validateProviderUrl('https://metadata.google.internal/v1')).toThrow();
    expect(validateProviderUrl('http://127.0.0.1:11434/v1')).toBe('http://127.0.0.1:11434/v1');
  });
});
