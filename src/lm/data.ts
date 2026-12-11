/** Built-in training corpora. */
import { Rng } from "../tensor/rng";

export interface Corpus {
  id: string;
  name: string;
  nameZh: string;
  text: string;
}

const NAMES = [
  "Aria",
  "Bram",
  "Cleo",
  "Dorian",
  "Elena",
  "Felix",
  "Greta",
  "Hugo",
  "Iris",
  "Jonas",
  "Kira",
  "Leo",
  "Mira",
  "Nolan",
  "Opal",
  "Pia",
  "Quinn",
  "Rosa",
  "Silas",
  "Tessa",
  "Uma",
  "Vera",
  "Wren",
  "Xander",
  "Yara",
  "Zane",
  "Alden",
  "Blythe",
  "Corin",
  "Delia",
  "Emrys",
  "Freya",
  "Gideon",
  "Hazel",
  "Ivo",
  "Juno",
  "Kael",
  "Lyra",
  "Maren",
  "Niall",
];

const STARTS = [
  "Al",
  "Be",
  "Ca",
  "Da",
  "El",
  "Fa",
  "Ga",
  "Ha",
  "Il",
  "Jo",
  "Ka",
  "La",
  "Ma",
  "Na",
  "Ol",
  "Pa",
  "Ra",
  "Sa",
  "Ta",
  "Va",
  "Wi",
  "Za",
];
const MIDDLES = ["ra", "li", "na", "ri", "lo", "mi", "sa", "vi", "da", "ne", "ro", "la", "ni", "ta", "le", "si"];
const ENDINGS = ["n", "s", "a", "el", "in", "or", "ia", "en", "us", "ah", "yn", "o"];

/** A list of invented names with regular structure (syllable + syllable + ending). */
export function makeNamesCorpus(seed = 7, count = 3000): string {
  const rng = new Rng(seed);
  const lines = new Set<string>(NAMES);
  while (lines.size < count) {
    const parts = 1 + rng.int(2);
    let name = STARTS[rng.int(STARTS.length)]!;
    for (let i = 0; i < parts; i++) name += MIDDLES[rng.int(MIDDLES.length)]!;
    if (rng.next() < 0.7) name += ENDINGS[rng.int(ENDINGS.length)]!;
    lines.add(name);
  }
  return Array.from(lines).join("\n") + "\n";
}

const PLACES = [
  "harbor",
  "forest",
  "market",
  "library",
  "garden",
  "station",
  "village",
  "castle",
  "river",
  "tower",
  "bakery",
  "observatory",
  "bridge",
  "meadow",
  "lighthouse",
];
const VERBS = ["walked to", "ran to", "hurried to", "wandered to", "returned to", "travelled to"];
const THINGS = [
  "a lantern",
  "an old map",
  "a silver key",
  "a warm loaf of bread",
  "a letter",
  "a red kite",
  "a small bell",
  "a basket of apples",
  "a compass",
  "a book of songs",
];
const VERBS2 = ["found", "carried", "bought", "lost", "borrowed", "hid"];
const MOODS = ["happy", "tired", "curious", "excited", "quiet", "proud", "sleepy", "brave"];
const TIMES = ["in the morning", "at noon", "in the evening", "at night", "before sunrise", "after the rain"];

/** Short invented story sentences with a consistent grammar. */
export function makeStoriesCorpus(seed = 11, count = 2500): string {
  const rng = new Rng(seed);
  const pick = <T>(arr: T[]) => arr[rng.int(arr.length)]!;
  const lines: string[] = [];
  for (let i = 0; i < count; i++) {
    const who = pick(NAMES);
    switch (rng.int(4)) {
      case 0:
        lines.push(`${who} ${pick(VERBS)} the ${pick(PLACES)} ${pick(TIMES)}.`);
        break;
      case 1:
        lines.push(`${who} ${pick(VERBS2)} ${pick(THINGS)} near the ${pick(PLACES)}.`);
        break;
      case 2:
        lines.push(`${who} was ${pick(MOODS)} because ${pick(NAMES)} ${pick(VERBS2)} ${pick(THINGS)}.`);
        break;
      default:
        lines.push(
          `${pick(TIMES).replace(/^./, (c) => c.toUpperCase())}, ${who} and ${pick(NAMES)} ${pick(VERBS)} the ${pick(PLACES)}.`,
        );
    }
  }
  return lines.join("\n") + "\n";
}

const PY_FUNCS = [
  [
    "clamp",
    "value, low, high",
    "    if value < low:\n        return low\n    if value > high:\n        return high\n    return value",
  ],
  ["mean", "numbers", "    total = 0\n    for n in numbers:\n        total += n\n    return total / len(numbers)"],
  [
    "count_vowels",
    "text",
    '    vowels = "aeiou"\n    count = 0\n    for ch in text.lower():\n        if ch in vowels:\n            count += 1\n    return count',
  ],
  [
    "reverse",
    "items",
    "    result = []\n    for i in range(len(items) - 1, -1, -1):\n        result.append(items[i])\n    return result",
  ],
  ["is_even", "n", "    return n % 2 == 0"],
  ["factorial", "n", "    result = 1\n    for i in range(2, n + 1):\n        result *= i\n    return result"],
  ["first", "items, default=None", "    if len(items) == 0:\n        return default\n    return items[0]"],
  ["squares", "numbers", "    out = []\n    for n in numbers:\n        out.append(n * n)\n    return out"],
  ["max_of", "a, b", "    if a > b:\n        return a\n    return b"],
  ["repeat", "text, times", '    result = ""\n    for i in range(times):\n        result += text\n    return result'],
  [
    "unique",
    "items",
    "    seen = []\n    for item in items:\n        if item not in seen:\n            seen.append(item)\n    return seen",
  ],
  [
    "sum_positive",
    "numbers",
    "    total = 0\n    for n in numbers:\n        if n > 0:\n            total += n\n    return total",
  ],
];

/** Small, regular Python snippets with varied names and constants. */
export function makeCodeCorpus(seed = 5, count = 900): string {
  const rng = new Rng(seed);
  const prefixes = ["", "safe_", "fast_", "my_", "util_"];
  const chunks: string[] = [];
  for (let i = 0; i < count; i++) {
    const [name, args, body] = PY_FUNCS[rng.int(PY_FUNCS.length)]!;
    const k = rng.int(10);
    chunks.push(`def ${prefixes[rng.int(prefixes.length)]}${name}_${k}(${args}):\n${body}\n`);
  }
  return chunks.join("\n");
}

export const CORPORA: Corpus[] = [
  { id: "names", name: "Invented names", nameZh: "虚构人名", text: makeNamesCorpus() },
  { id: "stories", name: "Tiny stories", nameZh: "微型故事", text: makeStoriesCorpus() },
  { id: "code", name: "Python snippets", nameZh: "Python 代码片段", text: makeCodeCorpus() },
];
