// Math-aware deterministic tokenizer for symbolic equations, LaTeX, and agent traces

const SPECIAL_TOKENS = [
  '<PAD>',
  '<BOS>',
  '<EOS>',
  '<UNK>',
  '<PROMPT>',
  '<THOUGHT>',
  '</THOUGHT>',
  '<TOOL>',
  '<PROOF>',
  '</PROOF>',
  '<ANSWER>',
  '</ANSWER>',
] as const;

const TOKEN_PATTERN =
  /<\/?(?:PAD|BOS|EOS|UNK|PROMPT|THOUGHT|TOOL|PROOF|ANSWER)>|\\[a-zA-Z]+|[A-Za-z_][A-Za-z0-9_]*|[0-9]+(?:\.[0-9]+)?|\s+|[+\-*/^=(){}\[\],.;:<>|!?']/g;

export class MathTokenizer {
  public readonly tokenToId = new Map<string, number>();
  public readonly idToToken: string[] = [];

  constructor(corpusTexts: string[]) {
    for (const tok of SPECIAL_TOKENS) {
      this.addToken(tok);
    }
    const counts = new Map<string, number>();
    for (const text of corpusTexts) {
      const pieces = text.match(TOKEN_PATTERN) ?? [];
      for (const piece of pieces) {
        counts.set(piece, (counts.get(piece) ?? 0) + 1);
      }
    }
    const sorted = [...counts.entries()].sort((a, b) => {
      if (b[1] !== a[1]) return b[1] - a[1];
      return a[0].localeCompare(b[0]);
    });
    for (const [tok] of sorted) {
      if (this.idToToken.length >= 1024) break;
      this.addToken(tok);
    }
  }

  static fromVocab(vocab: string[]): MathTokenizer {
    const tok = new MathTokenizer([]);
    tok.tokenToId.clear();
    tok.idToToken.length = 0;
    for (const item of vocab) {
      tok.addToken(item);
    }
    return tok;
  }

  private addToken(tok: string): number {
    const existing = this.tokenToId.get(tok);
    if (existing !== undefined) return existing;
    const id = this.idToToken.length;
    this.tokenToId.set(tok, id);
    this.idToToken.push(tok);
    return id;
  }

  get vocabSize(): number {
    return this.idToToken.length;
  }

  get padId(): number {
    return 0;
  }

  get bosId(): number {
    return 1;
  }

  get eosId(): number {
    return 2;
  }

  get unkId(): number {
    return 3;
  }

  encode(text: string, addBos = true, addEos = true): number[] {
    const ids: number[] = [];
    if (addBos) ids.push(this.bosId);
    const pieces = text.match(TOKEN_PATTERN) ?? [];
    for (const p of pieces) {
      ids.push(this.tokenToId.get(p) ?? this.unkId);
    }
    if (addEos) ids.push(this.eosId);
    return ids;
  }

  decode(ids: number[]): string {
    const out: string[] = [];
    for (const id of ids) {
      if (id === this.padId || id === this.bosId || id === this.eosId) continue;
      out.push(this.idToToken[id] ?? '');
    }
    return out.join('');
  }
}
