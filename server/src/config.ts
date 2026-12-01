import { randomBytes } from 'node:crypto';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { z } from 'zod';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const EnvSchema = z.object({
  NODE_ENV: z.enum(['development', 'production', 'test']).default('development'),
  PORT: z.coerce.number().int().min(1024).max(65535).default(4100),
  HOST: z.string().min(1).default('127.0.0.1'),
  ALLOWED_ORIGIN: z
    .string()
    .default('http://localhost:5173,http://127.0.0.1:5173'),
  VAULT_SECRET: z.string().optional(),
  DB_PATH: z.string().optional(),
  LLM_BASE_URL: z.string().optional(),
  LLM_API_KEY: z.string().optional(),
  LLM_MODEL: z.string().optional(),
});

export interface AppConfig {
  nodeEnv: 'development' | 'production' | 'test';
  port: number;
  host: string;
  allowedOrigins: string[];
  vaultSecret: Buffer;
  dbPath: string;
  llmBaseUrl: string;
  llmApiKey: string;
  llmModel: string;
}

export function loadConfig(): AppConfig {
  const parsed = EnvSchema.safeParse(process.env);
  if (!parsed.success) {
    throw new Error(`Invalid server configuration: ${parsed.error.message}`);
  }

  const data = parsed.data;
  if (data.NODE_ENV === 'production' && (!data.VAULT_SECRET || data.VAULT_SECRET.length < 32)) {
    throw new Error('VAULT_SECRET must be at least 32 characters in production');
  }

  const vaultSecretHex =
    data.VAULT_SECRET && data.VAULT_SECRET.length >= 32
      ? data.VAULT_SECRET
      : randomBytes(32).toString('hex');

  const vaultSecret = Buffer.from(
    vaultSecretHex.padEnd(64, '0').slice(0, 64),
    'hex',
  );
  const safeVaultSecret =
    vaultSecret.length === 32 ? vaultSecret : randomBytes(32);

  const defaultDbPath = path.resolve(__dirname, '..', '..', 'data', 'epochal-math.sqlite');
  const dbPath = data.DB_PATH && data.DB_PATH.trim().length > 0 ? data.DB_PATH.trim() : defaultDbPath;

  const allowedOrigins = data.ALLOWED_ORIGIN.split(',')
    .map((s) => s.trim())
    .filter((s) => s.length > 0);

  return {
    nodeEnv: data.NODE_ENV,
    port: data.PORT,
    host: data.HOST,
    allowedOrigins,
    vaultSecret: safeVaultSecret,
    dbPath,
    llmBaseUrl: data.LLM_BASE_URL?.trim() ?? '',
    llmApiKey: data.LLM_API_KEY?.trim() ?? '',
    llmModel: data.LLM_MODEL?.trim() ?? 'gpt-4o-mini',
  };
}
