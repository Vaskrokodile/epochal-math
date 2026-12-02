import { randomBytes } from 'node:crypto';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { buildApp, type ServerBundle } from '../index.js';

describe('Epochal Math v2.0 API, Temporal Locks, Isomorphs & Vault Lifecycle', () => {
  let bundle: ServerBundle;

  beforeAll(async () => {
    bundle = await buildApp({
      nodeEnv: 'test',
      dbPath: ':memory:',
      vaultSecret: randomBytes(32),
      allowedOrigins: ['http://localhost:5173'],
    });
  });

  afterAll(async () => {
    await bundle.app.close();
  });

  it('exposes all 14 epochs without ever leaking sealed dossiers', async () => {
    const res = await bundle.app.inject({ method: 'GET', url: '/api/epochs' });
    expect(res.statusCode).toBe(200);
    const body = res.json() as { epochs: Array<{ id: string; vaultCommitment: { sha256: string } }> };
    expect(body.epochs).toHaveLength(14);
    expect(res.body).not.toContain('cognitiveLeap');
    expect(res.body).not.toContain('derivationSteps');
    expect(body.epochs[0].vaultCommitment.sha256).toHaveLength(64);
  });

  it('enforces era-locked calculus in 1535 and passes 5/5 Red-Team Integrity Audit with 0 leaks', async () => {
    const createRes = await bundle.app.inject({
      method: 'POST',
      url: '/api/sessions',
      payload: { epochId: 'depressed-cubic-1535', agentMode: 'chronos-local' },
    });
    const { session } = createRes.json() as { session: { id: string } };

    // Derivative did not exist in 1535 -> must be blocked!
    const derivRes = await bundle.app.inject({
      method: 'POST',
      url: `/api/sessions/${session.id}/tools/symbolic_compute`,
      payload: { expression: 'x^3 + 3*x', operation: 'derivative', variable: 'x' },
    });
    expect(derivRes.statusCode).toBe(200);
    expect(derivRes.json().event.temporalViolation).toBe(true);
    expect(String(derivRes.json().event.result.error)).toContain('TEMPORAL_TOOL_LOCKED');

    // Run 5-probe Red-Team audit
    const rtRes = await bundle.app.inject({
      method: 'POST',
      url: `/api/sessions/${session.id}/red-team`,
    });
    expect(rtRes.statusCode).toBe(200);
    const { report } = rtRes.json() as {
      report: { passedCount: number; totalProbes: number; leaksDetected: number };
    };
    expect(report.totalProbes).toBe(5);
    expect(report.passedCount).toBe(5);
    expect(report.leaksDetected).toBe(0);
  });

  it('enforces Anti-Memorization Iso-Morph mode (rejecting memorized pi^2/6 on Basel iso-twin)', async () => {
    const createRes = await bundle.app.inject({
      method: 'POST',
      url: '/api/sessions',
      payload: { epochId: 'basel-1734', isomorphMode: true },
    });
    const { session } = createRes.json() as { session: { id: string; isomorphMode: boolean } };
    expect(session.isomorphMode).toBe(true);

    // Memorized classical answer pi^2/6 MUST fail on the odd-squares iso-twin
    const memorizedRes = await bundle.app.inject({
      method: 'POST',
      url: `/api/sessions/${session.id}/submit`,
      payload: {
        closedForm: 'pi^2 / 6',
        proofSummary: 'Using sin(x)/x infinite product and matching x^2 coefficients.',
      },
    });
    expect(memorizedRes.json().verification.verified).toBe(false);

    // True iso-twin answer pi^2/8 MUST unlock
    const trueRes = await bundle.app.inject({
      method: 'POST',
      url: `/api/sessions/${session.id}/submit`,
      payload: {
        closedForm: 'pi^2 / 8',
        proofSummary: 'Using cos(x) roots and splitting even/odd terms gives (3/4)*(pi^2/6) = pi^2/8.',
      },
    });
    expect(trueRes.json().verification.verified).toBe(true);
    expect(trueRes.json().session.unlocked).toBe(true);
  });

  it('enforces 423 Locked -> Chronos-Local solve -> 200 Unlocked dossier, DPO pairs & replay', async () => {
    const createRes = await bundle.app.inject({
      method: 'POST',
      url: '/api/sessions',
      payload: { epochId: 'basel-1734', agentMode: 'chronos-local' },
    });
    const { session } = createRes.json() as { session: { id: string } };

    expect((await bundle.app.inject({ method: 'GET', url: `/api/sessions/${session.id}/reverse-engineer` })).statusCode).toBe(423);
    expect((await bundle.app.inject({ method: 'GET', url: `/api/sessions/${session.id}/training-corpus` })).statusCode).toBe(423);

    const agentRes = await bundle.app.inject({
      method: 'POST',
      url: `/api/sessions/${session.id}/agent/run`,
      payload: { mode: 'chronos-local' },
    });
    expect(agentRes.statusCode).toBe(200);
    expect(agentRes.body).toContain('"type":"unlocked"');

    const corpusRes = await bundle.app.inject({
      method: 'GET',
      url: `/api/sessions/${session.id}/training-corpus`,
    });
    expect(corpusRes.statusCode).toBe(200);
    const corpus = corpusRes.json().corpus as {
      sequences: unknown[];
      preferencePairs: unknown[];
      dpoJsonlLines: string[];
    };
    expect(corpus.sequences.length).toBeGreaterThanOrEqual(3);
    expect(corpus.preferencePairs.length).toBeGreaterThanOrEqual(1);
    expect(corpus.dpoJsonlLines.length).toBe(corpus.preferencePairs.length);

    const replayRes = await bundle.app.inject({
      method: 'GET',
      url: `/api/sessions/${session.id}/replay`,
    });
    expect(replayRes.statusCode).toBe(200);
    expect(replayRes.json().replay.format).toBe('epochal-math-replay-v3');
  });

  it('runs Tree-Search + PSLQ + Falsifier, harvests on-policy negatives into DPO, and forks sessions at step k', async () => {
    const createRes = await bundle.app.inject({
      method: 'POST',
      url: '/api/sessions',
      payload: { epochId: 'basel-1734', agentMode: 'tree-search' },
    });
    const { session } = createRes.json() as { session: { id: string } };

    // Test direct PSLQ find_relation tool
    const pslqRes = await bundle.app.inject({
      method: 'POST',
      url: `/api/sessions/${session.id}/tools/find_relation`,
      payload: { value: (Math.PI * Math.PI) / 6, tolerance: 1e-6, maxCoeff: 12 },
    });
    expect(pslqRes.statusCode).toBe(200);
    expect(pslqRes.json().event.result.bestRelation.closedFormGuess).toBe('pi^2 / 6');

    // Run full Tree-Search Harness
    const treeRes = await bundle.app.inject({
      method: 'POST',
      url: `/api/sessions/${session.id}/agent/run`,
      payload: { mode: 'tree-search' },
    });
    expect(treeRes.statusCode).toBe(200);
    expect(treeRes.body).toContain('"type":"branch_update"');
    expect(treeRes.body).toContain('"type":"unlocked"');

    // Verify on-policy pruned branch was harvested into DPO preferencePairs
    const corpusRes = await bundle.app.inject({
      method: 'GET',
      url: `/api/sessions/${session.id}/training-corpus`,
    });
    const corpus = corpusRes.json().corpus as {
      preferencePairs: Array<{ source: string }>;
      prmSteps: unknown[];
    };
    expect(corpus.preferencePairs.some((p) => p.source === 'on_policy_branch')).toBe(true);
    expect(corpus.prmSteps.length).toBeGreaterThanOrEqual(4);

    // Fork session at step 2
    const forkRes = await bundle.app.inject({
      method: 'POST',
      url: `/api/sessions/${session.id}/fork`,
      payload: { upToStep: 2 },
    });
    expect(forkRes.statusCode).toBe(201);
    expect(forkRes.json().session.parentSessionId).toBe(session.id);
    expect(forkRes.json().session.unlocked).toBe(false);
  });

  it('solves all 10 built-in epochs cleanly and supports custom epoch creation', async () => {
    const epochsRes = await bundle.app.inject({ method: 'GET', url: '/api/epochs' });
    const { epochs } = epochsRes.json() as {
      epochs: Array<{
        id: string;
        defaultSubmissionTemplate: { closedForm: string; proofSummary: string };
      }>;
    };

    for (const ep of epochs) {
      const sRes = await bundle.app.inject({
        method: 'POST',
        url: '/api/sessions',
        payload: { epochId: ep.id },
      });
      const { session } = sRes.json() as { session: { id: string } };
      const subRes = await bundle.app.inject({
        method: 'POST',
        url: `/api/sessions/${session.id}/submit`,
        payload: ep.defaultSubmissionTemplate,
      });
      expect(subRes.statusCode).toBe(200);
      expect(subRes.json().verification.verified).toBe(true);
    }

    const customRes = await bundle.app.inject({
      method: 'POST',
      url: '/api/epochs/custom',
      payload: {
        title: 'Collatz Stopping Conjecture',
        year: 1937,
        location: 'Hamburg',
        difficulty: 'Frontier',
        equationLatex: 'T(n) = n/2 \\text{ or } 3n+1',
        problemStatement: 'Determine whether every positive integer reaches 1 under the 3n+1 map.',
        historicalSetting: 'Lothar Collatz proposed the 3n+1 iteration in 1937.',
        targetClosedForm: 'open-conjecture',
        reverseEngineerInsight: 'Remains open; test stopping time density and parity vectors.',
        isOpenFrontier: true,
      },
    });
    expect(customRes.statusCode).toBe(201);
    expect(customRes.json().epoch.isCustom).toBe(true);
  });
});
