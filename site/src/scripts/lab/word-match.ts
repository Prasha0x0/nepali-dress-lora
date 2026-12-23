interface Branch {
  next: Map<string, Branch>;
  english: string[];
}

function branch(): Branch {
  return { next: new Map(), english: [] };
}

interface Token {
  key: string;
  start: number;
  end: number;
}

// Keep combining signs and joiners inside words. Match on normalized keys,
// but keep UTF-16 offsets into the original input for rendering.
function tokens(text: string): Token[] {
  const pieces = text.matchAll(/[\p{L}\p{M}\p{N}_\u200c\u200d]+|\s+|[^\s]/gu);
  return Array.from(pieces, piece => {
    const value = piece[0];
    return {
      key: /^\s/u.test(value) ? ' ' : value.normalize('NFKC').toLowerCase().normalize('NFC'),
      start: piece.index,
      end: piece.index + value.length,
    };
  });
}

export function buildWordIndex(rows: readonly unknown[]): Branch {
  const root = branch();
  for (const row of rows) {
    if (!Array.isArray(row)) continue;
    const [english, devanagari, roman] = row;
    if (typeof english !== 'string' || !english.trim()) continue;
    for (const forms of [devanagari, roman]) {
      if (!Array.isArray(forms)) continue;
      for (const form of forms) {
        if (typeof form !== 'string' || !form.trim()) continue;
        let node = root;
        for (const { key } of tokens(form.trim())) {
          let child = node.next.get(key);
          if (!child) {
            child = branch();
            node.next.set(key, child);
          }
          node = child;
        }
        if (!node.english.includes(english)) node.english.push(english);
      }
    }
  }
  return root;
}

export interface WordMatch {
  start: number;
  end: number;
  english: readonly string[];
}

export function matchWords(text: string, index: Branch): WordMatch[] {
  const input = tokens(text);
  const matches: WordMatch[] = [];
  for (let i = 0; i < input.length;) {
    let node = index;
    let best: WordMatch | undefined;
    let next = i + 1;
    for (let j = i; j < input.length; j++) {
      const token = input[j]!;
      const child = node.next.get(token.key);
      if (!child) break;
      node = child;
      if (node.english.length) {
        best = { start: input[i]!.start, end: token.end, english: node.english };
        next = j + 1;
      }
    }
    if (best) matches.push(best);
    i = next;
  }
  return matches;
}
