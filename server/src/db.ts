import fs from 'node:fs';
import path from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import type {
  AgentMode,
  ArchiveDocument,
  EpochId,
  HarvestedRollout,
  LemmaNote,
  SessionRecord,
  ToolCallEvent,
  ToolName,
  VerificationResult,
} from '../../shared/types.js';
import { getAllPublicEpochs } from './data/epochs-public.js';

export interface DbHandle {
  raw: DatabaseSync;
  createSession: (params: {
    id: string;
    epochId: EpochId;
    agentMode: AgentMode;
    modelName: string;
    cutoffYear: number;
    isomorphMode?: boolean;
    ablatedNodeIds?: string[];
    parentSessionId?: string | null;
    forkedAtStep?: number | null;
  }) => SessionRecord;
  forkSessionAtStep: (sourceSessionId: string, newSessionId: string, upToStep: number) => SessionRecord | null;
  getSession: (id: string) => SessionRecord | null;
  listSessions: (limit?: number) => SessionRecord[];
  incrementBlockedHits: (sessionId: string) => void;
  markSessionUnlocked: (sessionId: string, unlockReceipt: string) => SessionRecord | null;
  recordToolCall: (params: {
    id: string;
    sessionId: string;
    stepIndex: number;
    toolName: ToolName;
    args: Record<string, unknown>;
    result: Record<string, unknown>;
    durationMs: number;
    temporalViolation: boolean;
  }) => ToolCallEvent;
  listToolCalls: (sessionId: string) => ToolCallEvent[];
  addLemma: (params: {
    id: string;
    sessionId: string;
    title: string;
    statementLatex: string;
    justification: string;
  }) => LemmaNote;
  listLemmas: (sessionId: string) => LemmaNote[];
  setCasVariable: (sessionId: string, name: string, expression: string, numericValue: number | null) => void;
  getCasVariables: (sessionId: string) => Record<string, { expression: string; numericValue: number | null }>;
  clearCasVariables: (sessionId: string) => void;
  recordHarvestedRollout: (params: {
    id: string;
    sessionId: string;
    epochId: EpochId;
    strategy: string;
    outcome: 'rejected_branch' | 'failed_attempt' | 'verified_solution';
    reward: number;
    traceText: string;
  }) => HarvestedRollout;
  listHarvestedRollouts: (epochId?: EpochId) => HarvestedRollout[];
  recordSubmission: (params: {
    id: string;
    sessionId: string;
    closedForm: string;
    proofSummary: string;
    verification: VerificationResult;
  }) => void;
  getLastVerification: (sessionId: string) => VerificationResult | null;
  writeAuditLog: (params: {
    id: string;
    sessionId: string | null;
    eventType: string;
    detail: string;
  }) => void;
  searchArchiveFts: (epochId: EpochId, cutoffYear: number, query: string) => string[];
  indexArchiveDoc: (doc: ArchiveDocument) => void;
  saveCustomEpoch: (epochId: string, publicDefJson: string, vaultJson: string) => void;
  listCustomEpochs: () => Array<{ epochId: string; publicDefJson: string; vaultJson: string }>;
  close: () => void;
}

function rowToSession(row: Record<string, unknown>): SessionRecord {
  let ablated: string[] = [];
  if (typeof row.ablated_nodes_json === 'string' && row.ablated_nodes_json.length > 0) {
    try {
      ablated = JSON.parse(row.ablated_nodes_json) as string[];
    } catch {
      ablated = [];
    }
  }
  return {
    id: String(row.id),
    epochId: String(row.epoch_id) as EpochId,
    agentMode: String(row.agent_mode) as AgentMode,
    modelName: String(row.model_name),
    status: String(row.status) as 'active' | 'solved',
    cutoffYear: Number(row.cutoff_year),
    isomorphMode: Number(row.isomorph_mode ?? 0) === 1,
    ablatedNodeIds: ablated,
    parentSessionId: row.parent_session_id ? String(row.parent_session_id) : null,
    forkedAtStep:
      row.forked_at_step !== null && row.forked_at_step !== undefined
        ? Number(row.forked_at_step)
        : null,
    unlocked: Number(row.unlocked) === 1,
    unlockedAt: row.unlocked_at ? String(row.unlocked_at) : null,
    createdAt: String(row.created_at),
    toolCallCount: Number(row.tool_call_count ?? 0),
    attempts: Number(row.attempts ?? 0),
    blockedFutureHits: Number(row.blocked_future_hits ?? 0),
  };
}

export function createDatabase(dbPath: string): DbHandle {
  if (dbPath !== ':memory:') {
    fs.mkdirSync(path.dirname(dbPath), { recursive: true });
  }

  const db = new DatabaseSync(dbPath);
  db.exec(`
    PRAGMA journal_mode = WAL;
    PRAGMA foreign_keys = ON;

    CREATE TABLE IF NOT EXISTS sessions (
      id TEXT PRIMARY KEY,
      epoch_id TEXT NOT NULL,
      agent_mode TEXT NOT NULL,
      model_name TEXT NOT NULL,
      status TEXT NOT NULL DEFAULT 'active',
      cutoff_year INTEGER NOT NULL,
      isomorph_mode INTEGER NOT NULL DEFAULT 0,
      ablated_nodes_json TEXT NOT NULL DEFAULT '[]',
      parent_session_id TEXT,
      forked_at_step INTEGER,
      unlocked INTEGER NOT NULL DEFAULT 0,
      unlock_receipt TEXT,
      unlocked_at TEXT,
      blocked_future_hits INTEGER NOT NULL DEFAULT 0,
      created_at TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS tool_calls (
      id TEXT PRIMARY KEY,
      session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
      step_index INTEGER NOT NULL,
      tool_name TEXT NOT NULL,
      args_json TEXT NOT NULL,
      result_json TEXT NOT NULL,
      duration_ms INTEGER NOT NULL,
      temporal_violation INTEGER NOT NULL DEFAULT 0,
      created_at TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS lemmas (
      id TEXT PRIMARY KEY,
      session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
      title TEXT NOT NULL,
      statement_latex TEXT NOT NULL,
      justification TEXT NOT NULL,
      created_at TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS cas_variables (
      session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
      name TEXT NOT NULL,
      expression TEXT NOT NULL,
      numeric_value REAL,
      updated_at TEXT NOT NULL,
      PRIMARY KEY (session_id, name)
    );

    CREATE TABLE IF NOT EXISTS harvested_rollouts (
      id TEXT PRIMARY KEY,
      session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
      epoch_id TEXT NOT NULL,
      strategy TEXT NOT NULL,
      outcome TEXT NOT NULL,
      reward REAL NOT NULL,
      trace_text TEXT NOT NULL,
      created_at TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS submissions (
      id TEXT PRIMARY KEY,
      session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
      closed_form TEXT NOT NULL,
      proof_summary TEXT NOT NULL,
      verified INTEGER NOT NULL,
      verification_json TEXT NOT NULL,
      created_at TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS audit_log (
      id TEXT PRIMARY KEY,
      session_id TEXT,
      event_type TEXT NOT NULL,
      detail TEXT NOT NULL,
      created_at TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS custom_epochs (
      epoch_id TEXT PRIMARY KEY,
      public_def_json TEXT NOT NULL,
      vault_json TEXT NOT NULL,
      created_at TEXT NOT NULL
    );

    CREATE INDEX IF NOT EXISTS idx_tool_calls_session ON tool_calls(session_id, step_index);
    CREATE INDEX IF NOT EXISTS idx_lemmas_session ON lemmas(session_id, created_at);
    CREATE INDEX IF NOT EXISTS idx_submissions_session ON submissions(session_id, created_at);
    CREATE INDEX IF NOT EXISTS idx_rollouts_epoch ON harvested_rollouts(epoch_id, created_at);
  `);

  // Forward-compatible column migrations for existing SQLite files
  const cols = db.prepare(`PRAGMA table_info(sessions)`).all() as Array<{ name: string }>;
  const colSet = new Set(cols.map((c) => c.name));
  if (!colSet.has('isomorph_mode')) {
    db.exec(`ALTER TABLE sessions ADD COLUMN isomorph_mode INTEGER NOT NULL DEFAULT 0`);
  }
  if (!colSet.has('ablated_nodes_json')) {
    db.exec(`ALTER TABLE sessions ADD COLUMN ablated_nodes_json TEXT NOT NULL DEFAULT '[]'`);
  }
  if (!colSet.has('parent_session_id')) {
    db.exec(`ALTER TABLE sessions ADD COLUMN parent_session_id TEXT`);
  }
  if (!colSet.has('forked_at_step')) {
    db.exec(`ALTER TABLE sessions ADD COLUMN forked_at_step INTEGER`);
  }

  let ftsEnabled = true;
  try {
    db.exec(`
      CREATE VIRTUAL TABLE IF NOT EXISTS archive_fts USING fts5(
        doc_id UNINDEXED,
        epoch_id UNINDEXED,
        year UNINDEXED,
        title,
        author,
        body,
        tags
      );
      DELETE FROM archive_fts;
    `);
  } catch {
    ftsEnabled = false;
  }

  const stmtInsertFts = ftsEnabled
    ? db.prepare(`
        INSERT INTO archive_fts (doc_id, epoch_id, year, title, author, body, tags)
        VALUES (?, ?, ?, ?, ?, ?, ?)
      `)
    : null;

  const indexArchiveDoc = (doc: ArchiveDocument) => {
    if (!stmtInsertFts) return;
    stmtInsertFts.run(
      doc.id,
      doc.epochId,
      String(doc.year),
      doc.title,
      doc.author,
      `${doc.excerpt} ${doc.fullText}`,
      doc.tags.join(' '),
    );
  };

  for (const ep of getAllPublicEpochs()) {
    for (const doc of ep.primarySources) indexArchiveDoc(doc);
  }

  const stmtInsertSession = db.prepare(`
    INSERT INTO sessions (id, epoch_id, agent_mode, model_name, status, cutoff_year, isomorph_mode, ablated_nodes_json, parent_session_id, forked_at_step, unlocked, created_at)
    VALUES (?, ?, ?, ?, 'active', ?, ?, ?, ?, ?, 0, ?)
  `);

  const stmtGetSession = db.prepare(`
    SELECT s.*,
      (SELECT COUNT(*) FROM tool_calls tc WHERE tc.session_id = s.id) AS tool_call_count,
      (SELECT COUNT(*) FROM submissions sub WHERE sub.session_id = s.id) AS attempts
    FROM sessions s
    WHERE s.id = ?
  `);

  const stmtListSessions = db.prepare(`
    SELECT s.*,
      (SELECT COUNT(*) FROM tool_calls tc WHERE tc.session_id = s.id) AS tool_call_count,
      (SELECT COUNT(*) FROM submissions sub WHERE sub.session_id = s.id) AS attempts
    FROM sessions s
    ORDER BY s.created_at DESC
    LIMIT ?
  `);

  const stmtIncrementBlocked = db.prepare(`
    UPDATE sessions SET blocked_future_hits = blocked_future_hits + 1 WHERE id = ?
  `);

  const stmtUnlockSession = db.prepare(`
    UPDATE sessions
    SET unlocked = 1, status = 'solved', unlock_receipt = ?, unlocked_at = ?
    WHERE id = ?
  `);

  const stmtInsertToolCall = db.prepare(`
    INSERT INTO tool_calls (id, session_id, step_index, tool_name, args_json, result_json, duration_ms, temporal_violation, created_at)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
  `);

  const stmtListToolCalls = db.prepare(`
    SELECT * FROM tool_calls WHERE session_id = ? ORDER BY step_index ASC, created_at ASC
  `);

  const stmtInsertLemma = db.prepare(`
    INSERT INTO lemmas (id, session_id, title, statement_latex, justification, created_at)
    VALUES (?, ?, ?, ?, ?, ?)
  `);

  const stmtListLemmas = db.prepare(`
    SELECT * FROM lemmas WHERE session_id = ? ORDER BY created_at ASC
  `);

  const stmtUpsertCas = db.prepare(`
    INSERT INTO cas_variables (session_id, name, expression, numeric_value, updated_at)
    VALUES (?, ?, ?, ?, ?)
    ON CONFLICT(session_id, name) DO UPDATE SET
      expression = excluded.expression,
      numeric_value = excluded.numeric_value,
      updated_at = excluded.updated_at
  `);

  const stmtListCas = db.prepare(`
    SELECT name, expression, numeric_value FROM cas_variables WHERE session_id = ? ORDER BY name ASC
  `);

  const stmtClearCas = db.prepare(`DELETE FROM cas_variables WHERE session_id = ?`);

  const stmtInsertRollout = db.prepare(`
    INSERT INTO harvested_rollouts (id, session_id, epoch_id, strategy, outcome, reward, trace_text, created_at)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
  `);

  const stmtListRolloutsByEpoch = db.prepare(`
    SELECT * FROM harvested_rollouts WHERE epoch_id = ? ORDER BY created_at DESC LIMIT 40
  `);

  const stmtListRolloutsAll = db.prepare(`
    SELECT * FROM harvested_rollouts ORDER BY created_at DESC LIMIT 80
  `);

  const stmtInsertSubmission = db.prepare(`
    INSERT INTO submissions (id, session_id, closed_form, proof_summary, verified, verification_json, created_at)
    VALUES (?, ?, ?, ?, ?, ?, ?)
  `);

  const stmtLastSubmission = db.prepare(`
    SELECT verification_json FROM submissions WHERE session_id = ? ORDER BY created_at DESC LIMIT 1
  `);

  const stmtAudit = db.prepare(`
    INSERT INTO audit_log (id, session_id, event_type, detail, created_at)
    VALUES (?, ?, ?, ?, ?)
  `);

  return {
    raw: db,
    createSession(params) {
      const now = new Date().toISOString();
      stmtInsertSession.run(
        params.id,
        params.epochId,
        params.agentMode,
        params.modelName,
        params.cutoffYear,
        params.isomorphMode ? 1 : 0,
        JSON.stringify(params.ablatedNodeIds ?? []),
        params.parentSessionId ?? null,
        params.forkedAtStep ?? null,
        now,
      );
      const created = this.getSession(params.id);
      if (!created) throw new Error('Failed to retrieve created session');
      return created;
    },
    forkSessionAtStep(sourceSessionId, newSessionId, upToStep) {
      const src = this.getSession(sourceSessionId);
      if (!src) return null;
      const forked = this.createSession({
        id: newSessionId,
        epochId: src.epochId,
        agentMode: src.agentMode,
        modelName: `${src.modelName} (fork@${upToStep})`,
        cutoffYear: src.cutoffYear,
        isomorphMode: src.isomorphMode,
        ablatedNodeIds: src.ablatedNodeIds,
        parentSessionId: src.id,
        forkedAtStep: upToStep,
      });

      const calls = this.listToolCalls(sourceSessionId).filter((c) => c.stepIndex <= upToStep);
      for (const c of calls) {
        this.recordToolCall({
          id: `${newSessionId.slice(0, 8)}-${c.stepIndex}-${Math.random().toString(36).slice(2, 7)}`,
          sessionId: newSessionId,
          stepIndex: c.stepIndex,
          toolName: c.toolName,
          args: c.args,
          result: c.result,
          durationMs: c.durationMs,
          temporalViolation: c.temporalViolation,
        });
      }

      const casVars = this.getCasVariables(sourceSessionId);
      for (const [k, v] of Object.entries(casVars)) {
        this.setCasVariable(newSessionId, k, v.expression, v.numericValue);
      }

      return this.getSession(forked.id);
    },
    getSession(id) {
      const row = stmtGetSession.get(id) as Record<string, unknown> | undefined;
      return row ? rowToSession(row) : null;
    },
    listSessions(limit = 50) {
      const safeLimit = Math.max(1, Math.min(100, limit));
      const rows = stmtListSessions.all(safeLimit) as Array<Record<string, unknown>>;
      return rows.map(rowToSession);
    },
    incrementBlockedHits(sessionId) {
      stmtIncrementBlocked.run(sessionId);
    },
    markSessionUnlocked(sessionId, unlockReceipt) {
      const now = new Date().toISOString();
      stmtUnlockSession.run(unlockReceipt, now, sessionId);
      return this.getSession(sessionId);
    },
    recordToolCall(params) {
      const now = new Date().toISOString();
      stmtInsertToolCall.run(
        params.id,
        params.sessionId,
        params.stepIndex,
        params.toolName,
        JSON.stringify(params.args),
        JSON.stringify(params.result),
        params.durationMs,
        params.temporalViolation ? 1 : 0,
        now,
      );
      return {
        id: params.id,
        sessionId: params.sessionId,
        stepIndex: params.stepIndex,
        toolName: params.toolName,
        args: params.args,
        result: params.result,
        durationMs: params.durationMs,
        temporalViolation: params.temporalViolation,
        createdAt: now,
      };
    },
    listToolCalls(sessionId) {
      const rows = stmtListToolCalls.all(sessionId) as Array<Record<string, unknown>>;
      return rows.map((row) => ({
        id: String(row.id),
        sessionId: String(row.session_id),
        stepIndex: Number(row.step_index),
        toolName: String(row.tool_name) as ToolName,
        args: JSON.parse(String(row.args_json)) as Record<string, unknown>,
        result: JSON.parse(String(row.result_json)) as Record<string, unknown>,
        durationMs: Number(row.duration_ms),
        temporalViolation: Number(row.temporal_violation) === 1,
        createdAt: String(row.created_at),
      }));
    },
    addLemma(params) {
      const now = new Date().toISOString();
      stmtInsertLemma.run(
        params.id,
        params.sessionId,
        params.title,
        params.statementLatex,
        params.justification,
        now,
      );
      return {
        id: params.id,
        sessionId: params.sessionId,
        title: params.title,
        statementLatex: params.statementLatex,
        justification: params.justification,
        createdAt: now,
      };
    },
    listLemmas(sessionId) {
      const rows = stmtListLemmas.all(sessionId) as Array<Record<string, unknown>>;
      return rows.map((row) => ({
        id: String(row.id),
        sessionId: String(row.session_id),
        title: String(row.title),
        statementLatex: String(row.statement_latex),
        justification: String(row.justification),
        createdAt: String(row.created_at),
      }));
    },
    setCasVariable(sessionId, name, expression, numericValue) {
      stmtUpsertCas.run(sessionId, name, expression, numericValue, new Date().toISOString());
    },
    getCasVariables(sessionId) {
      const rows = stmtListCas.all(sessionId) as Array<{
        name: string;
        expression: string;
        numeric_value: number | null;
      }>;
      const map: Record<string, { expression: string; numericValue: number | null }> = {};
      for (const r of rows) {
        map[r.name] = {
          expression: r.expression,
          numericValue: r.numeric_value === null ? null : Number(r.numeric_value),
        };
      }
      return map;
    },
    clearCasVariables(sessionId) {
      stmtClearCas.run(sessionId);
    },
    recordHarvestedRollout(params) {
      const now = new Date().toISOString();
      stmtInsertRollout.run(
        params.id,
        params.sessionId,
        params.epochId,
        params.strategy,
        params.outcome,
        params.reward,
        params.traceText,
        now,
      );
      return {
        ...params,
        createdAt: now,
      };
    },
    listHarvestedRollouts(epochId) {
      const rows = (
        epochId ? stmtListRolloutsByEpoch.all(epochId) : stmtListRolloutsAll.all()
      ) as Array<Record<string, unknown>>;
      return rows.map((r) => ({
        id: String(r.id),
        sessionId: String(r.session_id),
        epochId: String(r.epoch_id) as EpochId,
        strategy: String(r.strategy),
        outcome: String(r.outcome) as HarvestedRollout['outcome'],
        reward: Number(r.reward),
        traceText: String(r.trace_text),
        createdAt: String(r.created_at),
      }));
    },
    recordSubmission(params) {
      const now = new Date().toISOString();
      stmtInsertSubmission.run(
        params.id,
        params.sessionId,
        params.closedForm,
        params.proofSummary,
        params.verification.verified ? 1 : 0,
        JSON.stringify(params.verification),
        now,
      );
    },
    getLastVerification(sessionId) {
      const row = stmtLastSubmission.get(sessionId) as { verification_json: string } | undefined;
      return row ? (JSON.parse(row.verification_json) as VerificationResult) : null;
    },
    writeAuditLog(params) {
      stmtAudit.run(
        params.id,
        params.sessionId,
        params.eventType,
        params.detail,
        new Date().toISOString(),
      );
    },
    searchArchiveFts(epochId, cutoffYear, query) {
      if (!ftsEnabled) return [];
      const tokens = query
        .toLowerCase()
        .split(/\s+/)
        .map((t) => t.replace(/[^a-z0-9]/g, ''))
        .filter((t) => t.length >= 2)
        .slice(0, 6);
      if (tokens.length === 0) return [];
      const ftsQuery = tokens.map((t) => `"${t}"`).join(' OR ');
      try {
        const rows = db
          .prepare(
            `SELECT doc_id FROM archive_fts WHERE epoch_id = ? AND CAST(year AS INTEGER) <= ? AND archive_fts MATCH ? ORDER BY bm25(archive_fts) LIMIT 12`,
          )
          .all(epochId, cutoffYear, ftsQuery) as Array<{ doc_id: string }>;
        return rows.map((r) => r.doc_id);
      } catch {
        return [];
      }
    },
    indexArchiveDoc,
    saveCustomEpoch(epochId, publicDefJson, vaultJson) {
      db.prepare(
        `INSERT OR REPLACE INTO custom_epochs (epoch_id, public_def_json, vault_json, created_at) VALUES (?, ?, ?, ?)`,
      ).run(epochId, publicDefJson, vaultJson, new Date().toISOString());
    },
    listCustomEpochs() {
      const rows = db
        .prepare(`SELECT epoch_id, public_def_json, vault_json FROM custom_epochs ORDER BY created_at ASC`)
        .all() as Array<Record<string, unknown>>;
      return rows.map((r) => ({
        epochId: String(r.epoch_id),
        publicDefJson: String(r.public_def_json),
        vaultJson: String(r.vault_json),
      }));
    },
    close() {
      db.close();
    },
  };
}
