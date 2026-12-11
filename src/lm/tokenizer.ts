/**
 * Character-level tokenizer: the vocabulary is the sorted set of distinct
 * characters in the training text. Simple, lossless and easy to inspect, which
 * makes it a good fit for a teaching-scale language model.
 */
export class CharTokenizer {
  readonly chars: string[];
  private readonly index = new Map<string, number>();

  constructor(chars: string[]) {
    this.chars = chars.slice();
    this.chars.forEach((c, i) => this.index.set(c, i));
  }

  static fromText(text: string): CharTokenizer {
    return new CharTokenizer(Array.from(new Set(Array.from(text))).sort());
  }

  get vocabSize(): number {
    return this.chars.length;
  }

  /** Encode text; characters outside the vocabulary are skipped and counted. */
  encode(text: string): { ids: number[]; skipped: number } {
    const ids: number[] = [];
    let skipped = 0;
    for (const c of Array.from(text)) {
      const id = this.index.get(c);
      if (id === undefined) skipped++;
      else ids.push(id);
    }
    return { ids, skipped };
  }

  decode(ids: ArrayLike<number>): string {
    let s = "";
    for (let i = 0; i < ids.length; i++) s += this.chars[ids[i]!] ?? "";
    return s;
  }

  /** Human-readable label for a token (whitespace made visible). */
  label(id: number): string {
    const c = this.chars[id] ?? "?";
    if (c === "\n") return "↵";
    if (c === " ") return "␣";
    if (c === "\t") return "⇥";
    return c;
  }
}
