import type { LlmProviderKind, ToolName } from '../../../shared/types.js';

export interface UnifiedMessage {
  role: 'system' | 'user' | 'assistant' | 'tool';
  content: string;
  toolCallId?: string;
  toolName?: string;
  toolCalls?: Array<{ id: string; name: ToolName; args: Record<string, unknown> }>;
}

export interface UnifiedLlmTurn {
  text: string;
  reasoning?: string;
  toolCalls: Array<{ id: string; name: ToolName; args: Record<string, unknown> }>;
}

export interface ToolSchemaSpec {
  name: ToolName;
  description: string;
  parameters: Record<string, unknown>;
}

export function validateProviderUrl(rawUrl: string): string {
  const url = new URL(rawUrl);
  const host = url.hostname.toLowerCase().replace(/^\[|\]$/g, '');
  const isLocal = host === '127.0.0.1' || host === 'localhost';
  const isBlockedMetadataOrPrivate =
    host === '0.0.0.0' ||
    host === '::' ||
    host === '::1' ||
    host.startsWith('::ffff:') ||
    host === 'metadata.google.internal' ||
    /^\d+$/.test(host) ||
    /^0x[0-9a-f]+$/i.test(host) ||
    /^(10\.|127\.|172\.(1[6-9]|2\d|3[01])\.|192\.168\.|169\.254\.)/.test(host);

  if (url.protocol === 'https:') {
    if (isBlockedMetadataOrPrivate) {
      throw new Error('Blocked private or metadata network URL for LLM provider.');
    }
    return url.toString().replace(/\/+$/, '');
  }
  if (url.protocol === 'http:' && isLocal) {
    return url.toString().replace(/\/+$/, '');
  }
  throw new Error('Provider URL must use https:// (or http://localhost / http://127.0.0.1).');
}

export async function callUnifiedLlm(params: {
  provider: LlmProviderKind;
  baseUrl: string;
  apiKey?: string;
  model: string;
  messages: UnifiedMessage[];
  tools: ToolSchemaSpec[];
  signal?: AbortSignal;
}): Promise<UnifiedLlmTurn> {
  const base = validateProviderUrl(params.baseUrl);

  if (params.provider === 'anthropic') {
    const endpoint = base.endsWith('/messages') ? base : `${base}/messages`;
    const systemText = params.messages
      .filter((m) => m.role === 'system')
      .map((m) => m.content)
      .join('\n\n');

    const anthropicMessages: Array<{ role: 'user' | 'assistant'; content: unknown }> = [];
    for (const m of params.messages) {
      if (m.role === 'system') continue;
      if (m.role === 'user') {
        anthropicMessages.push({ role: 'user', content: m.content });
      } else if (m.role === 'assistant') {
        const blocks: unknown[] = [];
        if (m.content) blocks.push({ type: 'text', text: m.content });
        for (const tc of m.toolCalls ?? []) {
          blocks.push({ type: 'tool_use', id: tc.id, name: tc.name, input: tc.args });
        }
        anthropicMessages.push({ role: 'assistant', content: blocks });
      } else if (m.role === 'tool') {
        anthropicMessages.push({
          role: 'user',
          content: [{ type: 'tool_result', tool_use_id: m.toolCallId ?? 'tool', content: m.content }],
        });
      }
    }

    const res = await fetch(endpoint, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'anthropic-version': '2023-06-01',
        ...(params.apiKey ? { 'x-api-key': params.apiKey } : {}),
      },
      body: JSON.stringify({
        model: params.model,
        max_tokens: 2048,
        system: systemText,
        messages: anthropicMessages,
        tools: params.tools.map((t) => ({
          name: t.name,
          description: t.description,
          input_schema: t.parameters,
        })),
      }),
      signal: params.signal,
    });

    if (!res.ok) throw new Error(`Anthropic provider returned HTTP ${res.status}`);
    const data = (await res.json()) as {
      content?: Array<{
        type: string;
        text?: string;
        thinking?: string;
        id?: string;
        name?: string;
        input?: Record<string, unknown>;
      }>;
    };

    const texts: string[] = [];
    const thinkings: string[] = [];
    const toolCalls: UnifiedLlmTurn['toolCalls'] = [];
    for (const blk of data.content ?? []) {
      if (blk.type === 'text' && blk.text) texts.push(blk.text);
      if (blk.type === 'thinking' && blk.thinking) thinkings.push(blk.thinking);
      if (blk.type === 'tool_use' && blk.name) {
        toolCalls.push({
          id: blk.id ?? `call_${toolCalls.length}`,
          name: blk.name as ToolName,
          args: blk.input ?? {},
        });
      }
    }
    return {
      text: texts.join('\n').trim(),
      reasoning: thinkings.join('\n').trim() || undefined,
      toolCalls,
    };
  }

  if (params.provider === 'gemini') {
    const endpoint = base.includes(':generateContent')
      ? base
      : `${base}/models/${encodeURIComponent(params.model)}:generateContent`;
    const systemText = params.messages
      .filter((m) => m.role === 'system')
      .map((m) => m.content)
      .join('\n\n');

    const contents: Array<{ role: 'user' | 'model'; parts: unknown[] }> = [];
    for (const m of params.messages) {
      if (m.role === 'system') continue;
      if (m.role === 'user') {
        contents.push({ role: 'user', parts: [{ text: m.content }] });
      } else if (m.role === 'assistant') {
        const parts: unknown[] = [];
        if (m.content) parts.push({ text: m.content });
        for (const tc of m.toolCalls ?? []) {
          parts.push({ functionCall: { name: tc.name, args: tc.args } });
        }
        contents.push({ role: 'model', parts });
      } else if (m.role === 'tool') {
        let parsedObj: Record<string, unknown> = { output: m.content };
        try {
          parsedObj = JSON.parse(m.content) as Record<string, unknown>;
        } catch {
          // keep wrapped
        }
        contents.push({
          role: 'user',
          parts: [{ functionResponse: { name: m.toolName ?? 'tool', response: parsedObj } }],
        });
      }
    }

    const urlWithKey = params.apiKey ? `${endpoint}?key=${encodeURIComponent(params.apiKey)}` : endpoint;
    const res = await fetch(urlWithKey, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        systemInstruction: { parts: [{ text: systemText }] },
        contents,
        tools: [
          {
            functionDeclarations: params.tools.map((t) => ({
              name: t.name,
              description: t.description,
              parameters: t.parameters,
            })),
          },
        ],
      }),
      signal: params.signal,
    });

    if (!res.ok) throw new Error(`Gemini provider returned HTTP ${res.status}`);
    const data = (await res.json()) as {
      candidates?: Array<{
        content?: {
          parts?: Array<{
            text?: string;
            thought?: boolean;
            functionCall?: { name: string; args?: Record<string, unknown> };
          }>;
        };
      }>;
    };

    const parts = data.candidates?.[0]?.content?.parts ?? [];
    const texts: string[] = [];
    const thoughts: string[] = [];
    const toolCalls: UnifiedLlmTurn['toolCalls'] = [];
    for (const p of parts) {
      if (p.text) {
        if (p.thought) thoughts.push(p.text);
        else texts.push(p.text);
      }
      if (p.functionCall?.name) {
        toolCalls.push({
          id: `gem_${toolCalls.length}`,
          name: p.functionCall.name as ToolName,
          args: p.functionCall.args ?? {},
        });
      }
    }
    return {
      text: texts.join('\n').trim(),
      reasoning: thoughts.join('\n').trim() || undefined,
      toolCalls,
    };
  }

  // OpenAI & Ollama compatible Chat Completions (preserves reasoning_content for DeepSeek-R1 / o-series!)
  const endpoint = base.endsWith('/chat/completions') ? base : `${base}/chat/completions`;
  const headers: Record<string, string> = { 'Content-Type': 'application/json' };
  if (params.apiKey?.trim()) headers.Authorization = `Bearer ${params.apiKey.trim()}`;

  const openAiMsgs = params.messages.map((m) => {
    if (m.role === 'tool') {
      return { role: 'tool', tool_call_id: m.toolCallId ?? 'call_0', content: m.content };
    }
    if (m.role === 'assistant' && m.toolCalls && m.toolCalls.length > 0) {
      return {
        role: 'assistant',
        content: m.content || null,
        tool_calls: m.toolCalls.map((tc) => ({
          id: tc.id,
          type: 'function',
          function: { name: tc.name, arguments: JSON.stringify(tc.args) },
        })),
      };
    }
    return { role: m.role, content: m.content };
  });

  const res = await fetch(endpoint, {
    method: 'POST',
    headers,
    body: JSON.stringify({
      model: params.model,
      messages: openAiMsgs,
      tools: params.tools.map((t) => ({
        type: 'function',
        function: { name: t.name, description: t.description, parameters: t.parameters },
      })),
      tool_choice: 'auto',
      temperature: 0.2,
    }),
    signal: params.signal,
  });

  if (!res.ok) throw new Error(`LLM provider returned HTTP ${res.status}`);
  const data = (await res.json()) as {
    choices?: Array<{
      message?: {
        content?: string | null;
        reasoning_content?: string | null;
        tool_calls?: Array<{ id: string; function: { name: string; arguments: string } }>;
      };
    }>;
  };
  const msg = data.choices?.[0]?.message;
  if (!msg) throw new Error('Empty response from LLM provider');

  const toolCalls: UnifiedLlmTurn['toolCalls'] = (msg.tool_calls ?? []).map((tc) => {
    let args: Record<string, unknown> = {};
    try {
      args = JSON.parse(tc.function.arguments || '{}') as Record<string, unknown>;
    } catch {
      args = {};
    }
    return { id: tc.id, name: tc.function.name as ToolName, args };
  });

  return {
    text: (msg.content ?? '').trim(),
    reasoning: msg.reasoning_content?.trim() || undefined,
    toolCalls,
  };
}
