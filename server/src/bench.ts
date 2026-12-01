// Headless Benchmark CLI: npm run bench [-- --mode tree-search|chronos-local --isomorph]
import { randomBytes, randomUUID } from 'node:crypto';
import { getAllPublicEpochs } from './data/epochs-public.js';
import { createDatabase } from './db.js';
import { runAgentLoop } from './engine/agent-harness.js';
import { VaultManager } from './engine/vault.js';

const args = process.argv.slice(2);
const modeArg = args.includes('--chronos') ? 'chronos-local' : 'tree-search';
const isomorphMode = args.includes('--isomorph');

async function main() {
  const db = createDatabase(':memory:');
  const vault = new VaultManager(randomBytes(32));
  const epochs = getAllPublicEpochs();

  const rows: Array<{
    epochId: string;
    year: number;
    solved: boolean;
    toolCalls: number;
    blocked: number;
    harvestedNegs: number;
    dpoPairs: number;
    durationMs: number;
  }> = [];

  for (const ep of epochs) {
    const t0 = Date.now();
    const session = db.createSession({
      id: randomUUID(),
      epochId: ep.id,
      agentMode: modeArg,
      modelName: `Bench-${modeArg}`,
      cutoffYear: ep.year,
      isomorphMode,
    });

    await runAgentLoop({
      db,
      sessionId: session.id,
      mode: modeArg,
      strictTemporalMode: true,
      emit: () => {},
    });

    const finalSess = db.getSession(session.id)!;
    const corpus = vault.buildTrainingCorpus(db, session.id);
    const harvestedNegs = db
      .listHarvestedRollouts(ep.id)
      .filter((r) => r.outcome !== 'verified_solution').length;

    rows.push({
      epochId: ep.id,
      year: ep.year,
      solved: finalSess.unlocked,
      toolCalls: finalSess.toolCallCount,
      blocked: finalSess.blockedFutureHits,
      harvestedNegs,
      dpoPairs: corpus.ok ? corpus.corpus.preferencePairs.length : 0,
      durationMs: Date.now() - t0,
    });
  }

  const solvedCount = rows.filter((r) => r.solved).length;
  const avgTools = (rows.reduce((a, b) => a + b.toolCalls, 0) / rows.length).toFixed(1);
  const totalDpo = rows.reduce((a, b) => a + b.dpoPairs, 0);

  process.stdout.write(
    `\nEpochal Math v3.0 Benchmark (${modeArg}, isomorph=${isomorphMode})\n` +
      `====================================================================\n` +
      `Pass@1: ${solvedCount}/${rows.length} (${Math.round((solvedCount / rows.length) * 100)}%) | Avg Tools: ${avgTools} | Total DPO Pairs: ${totalDpo}\n\n`,
  );

  for (const r of rows) {
    process.stdout.write(
      `${r.solved ? 'PASS' : 'FAIL'} | ${String(r.year)} | ${r.epochId.padEnd(26)} | tools=${String(r.toolCalls).padStart(2)} | dpo=${String(r.dpoPairs).padStart(2)} | ${r.durationMs}ms\n`,
    );
  }

  db.close();
  process.exit(solvedCount === rows.length ? 0 : 1);
}

void main();
