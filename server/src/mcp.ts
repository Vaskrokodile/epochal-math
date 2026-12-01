// Standalone Model Context Protocol (MCP) stdio JSON-RPC server for Epochal Math
// Allows external AI agents (Claude Code, Codex, OpenHands, Python RL scripts) to connect to Time Portals.

import { randomUUID } from 'node:crypto';
import readline from 'node:readline';
import type { EpochId, ToolName } from '../../shared/types.js';
import { loadConfig } from './config.js';
import { getAllPublicEpochs, getPublicEpochById } from './data/epochs-public.js';
import { createDatabase } from './db.js';
import { executeSessionTool } from './engine/agent-harness.js';
import { VaultManager } from './engine/vault.js';

const config = loadConfig();
const db = createDatabase(config.dbPath);
const vault = new VaultManager(config.vaultSecret);

const MCP_TOOLS = [
  {
    name: 'list_epochs',
    description: 'List all available historical mathematical Time Portal epochs and their cutoff years.',
    inputSchema: { type: 'object', properties: {} },
  },
  {
    name: 'create_portal_session',
    description: 'Create a temporally frozen mathematical session for an epoch (supports anti-memorization isomorphMode).',
    inputSchema: {
      type: 'object',
      properties: {
        epochId: { type: 'string' },
        isomorphMode: { type: 'boolean' },
      },
      required: ['epochId'],
    },
  },
  {
    name: 'run_portal_tool',
    description: 'Execute a Time Portal tool (archive_search, archive_fetch, send_letter, symbolic_compute, numerical_experiment, scratchpad_lemma, submit_solution).',
    inputSchema: {
      type: 'object',
      properties: {
        sessionId: { type: 'string' },
        toolName: { type: 'string' },
        args: { type: 'object' },
      },
      required: ['sessionId', 'toolName', 'args'],
    },
  },
  {
    name: 'get_reverse_engineer_vault',
    description: 'Fetch the Reverse-Engineering Vault for a session (returns 423 Locked until verified solved).',
    inputSchema: {
      type: 'object',
      properties: { sessionId: { type: 'string' } },
      required: ['sessionId'],
    },
  },
];

interface JsonRpcReq {
  jsonrpc: '2.0';
  id?: string | number | null;
  method: string;
  params?: Record<string, unknown>;
}

function writeResp(id: string | number | null | undefined, result: unknown) {
  process.stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: id ?? null, result })}\n`);
}

function writeError(id: string | number | null | undefined, code: number, message: string) {
  process.stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: id ?? null, error: { code, message } })}\n`);
}

const rl = readline.createInterface({ input: process.stdin, terminal: false });

rl.on('line', (line) => {
  const trimmed = line.trim();
  if (!trimmed) return;
  let req: JsonRpcReq;
  try {
    req = JSON.parse(trimmed) as JsonRpcReq;
  } catch {
    writeError(null, -32700, 'Parse error');
    return;
  }

  if (req.method === 'initialize') {
    writeResp(req.id, {
      protocolVersion: '2024-11-05',
      serverInfo: { name: 'epochal-math-mcp', version: '2.0.0' },
      capabilities: { tools: {} },
    });
    return;
  }

  if (req.method === 'tools/list') {
    writeResp(req.id, { tools: MCP_TOOLS });
    return;
  }

  if (req.method === 'tools/call') {
    const name = String(req.params?.name ?? '');
    const args = (req.params?.arguments ?? {}) as Record<string, unknown>;

    try {
      if (name === 'list_epochs') {
        const epochs = getAllPublicEpochs().map((e) => ({
          id: e.id,
          title: e.title,
          year: e.year,
          cutoffDate: e.cutoffDate,
          equationLatex: e.equationLatex,
          vaultCommitment: vault.getCommitment(e.id),
        }));
        writeResp(req.id, { content: [{ type: 'text', text: JSON.stringify(epochs, null, 2) }] });
        return;
      }

      if (name === 'create_portal_session') {
        const epochId = String(args.epochId ?? '') as EpochId;
        const ep = getPublicEpochById(epochId);
        if (!ep) {
          writeError(req.id, -32602, `Unknown epochId: ${epochId}`);
          return;
        }
        const session = db.createSession({
          id: randomUUID(),
          epochId: ep.id,
          agentMode: 'live-llm',
          modelName: 'MCP External Agent',
          cutoffYear: ep.year,
          isomorphMode: Boolean(args.isomorphMode),
        });
        writeResp(req.id, {
          content: [{ type: 'text', text: JSON.stringify({ session, problem: ep.problemStatement, equation: ep.equationLatex }, null, 2) }],
        });
        return;
      }

      if (name === 'run_portal_tool') {
        const sessionId = String(args.sessionId ?? '');
        const toolName = String(args.toolName ?? '') as ToolName;
        const toolArgs = (args.args ?? {}) as Record<string, unknown>;
        const stepIndex = db.listToolCalls(sessionId).length + 1;
        const res = executeSessionTool(db, sessionId, stepIndex, toolName, toolArgs, true);
        writeResp(req.id, { content: [{ type: 'text', text: JSON.stringify(res, null, 2) }] });
        return;
      }

      if (name === 'get_reverse_engineer_vault') {
        const sessionId = String(args.sessionId ?? '');
        const res = vault.unlockDossierForSession(db, sessionId);
        writeResp(req.id, { content: [{ type: 'text', text: JSON.stringify(res, null, 2) }] });
        return;
      }

      writeError(req.id, -32601, `Unknown tool: ${name}`);
    } catch (err) {
      writeError(req.id, -32000, err instanceof Error ? err.message : 'Tool error');
    }
    return;
  }

  if (req.id !== undefined) {
    writeResp(req.id, {});
  }
});
