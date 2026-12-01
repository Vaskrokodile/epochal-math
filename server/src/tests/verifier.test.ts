import { describe, expect, it } from 'vitest';
import { verifySubmission } from '../engine/verifier.js';

describe('Deterministic mathematical verifiers', () => {
  it('accepts exact symbolic Basel solution and rejects decimal-only or anachronisms', () => {
    const pass = verifySubmission({
      epochId: 'basel-1734',
      closedForm: 'pi^2 / 6',
      proofSummary:
        'Using Newton power series sin(x)/x = 1 - x^2/6 + ... and matching roots ±k*pi via Vieta infinite product gives sum(1/n^2) = pi^2/6.',
    });
    expect(pass.verified).toBe(true);
    expect(pass.unlockReceipt).toBeTruthy();

    const decimalFail = verifySubmission({
      epochId: 'basel-1734',
      closedForm: '1.6449340668',
      proofSummary: 'By numerical acceleration of the sine series roots.',
    });
    expect(decimalFail.verified).toBe(false);

    const anachronismFail = verifySubmission({
      epochId: 'basel-1734',
      closedForm: 'pi^2 / 6',
      proofSummary: 'By Parseval identity on Fourier series of f(x) = x.',
      strictTemporalMode: true,
    });
    expect(anachronismFail.verified).toBe(false);
    expect(anachronismFail.anachronisms).toContain('parseval');
    expect(anachronismFail.anachronisms).toContain('fourier');
  });

  it('verifies depressed cubic formula across all (p, q) pairs', () => {
    const pass = verifySubmission({
      epochId: 'depressed-cubic-1535',
      closedForm: 'cbrt(q/2 + sqrt((q/2)^2 + (p/3)^3)) + cbrt(q/2 - sqrt((q/2)^2 + (p/3)^3))',
      proofSummary:
        'Using the substitution x = u - v and imposing 3uv = p reduces x^3 + px = q to a quadratic in u^3.',
    });
    expect(pass.verified).toBe(true);

    const wrong = verifySubmission({
      epochId: 'depressed-cubic-1535',
      closedForm: 'cbrt(q) - p',
      proofSummary: 'Naive substitution x = u - v.',
    });
    expect(wrong.verified).toBe(false);
  });

  it('verifies Königsberg impossibility and parity condition', () => {
    const pass = verifySubmission({
      epochId: 'konigsberg-1735',
      closedForm: 'impossible; odd_degrees <= 2',
      proofSummary:
        'Every intermediate landmass entered and exited uses two bridges, forcing even degree. Only 0 or 2 odd-degree vertices can exist; Königsberg has 4 odd vertices.',
    });
    expect(pass.verified).toBe(true);

    const fail = verifySubmission({
      epochId: 'konigsberg-1735',
      closedForm: 'possible',
      proofSummary: 'Start on island A and cross all bridges.',
    });
    expect(fail.verified).toBe(false);
  });

  it('verifies Gaussian integral symbolic sqrt(pi)', () => {
    const pass = verifySubmission({
      epochId: 'gaussian-integral-1778',
      closedForm: 'sqrt(pi)',
      proofSummary:
        'Squaring I into I^2 over R^2 and transforming to polar coordinates dx dy = r dr dtheta gives 2*pi * 1/2 = pi.',
    });
    expect(pass.verified).toBe(true);
  });

  it('verifies Brachistochrone cycloid and Fermat-Snell proof', () => {
    const pass = verifySubmission({
      epochId: 'brachistochrone-1696',
      closedForm: 'cycloid; y * (1 + (y\')^2) = C',
      proofSummary:
        'By Fermat principle of least time and Snell refraction law sin(alpha)/sqrt(2gy) = const, we get y*(1+(y\')^2)=C, an inverted cycloid.',
    });
    expect(pass.verified).toBe(true);

    const lagrangeFail = verifySubmission({
      epochId: 'brachistochrone-1696',
      closedForm: 'cycloid; y * (1 + (y\')^2) = C',
      proofSummary: 'Apply the Euler-Lagrange equation and Beltrami identity.',
      strictTemporalMode: true,
    });
    expect(lagrangeFail.verified).toBe(false);
    expect(lagrangeFail.anachronisms).toContain('euler-lagrange');
  });

  it('verifies Prime Density x / ln(x) asymptotics', () => {
    const pass = verifySubmission({
      epochId: 'prime-density-1792',
      closedForm: 'x / ln(x)',
      proofSummary:
        'Empirical chiliad tables and Euler reciprocal sum suggest local prime density 1/ln(x).',
    });
    expect(pass.verified).toBe(true);
  });
});
