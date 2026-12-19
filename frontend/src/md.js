// If an AI squashes a Markdown table onto one line ("| a | b | |---|---| | 1 | 2 |"), put each row back on its own line.
const fixTables = t => t.split("\n").map(l => /\|\s*:?-{3,}:?\s*\|/.test(l) && (l.match(/\|\s+\|/g) || []).length >= 2 ? l.replace(/\|\s+\|/g, "|\n|") : l).join("\n");

// Many AI models write math as \[ ... \] and \( ... \). Convert to $$ ... $$ and $ ... $ for remark-math.
export const fixMath = t => fixTables(t || "")
  .replace(/\\\[([\s\S]+?)\\\]/g, (_, m) => "\n\n$$\n" + m.trim() + "\n$$\n\n")
  .replace(/\\\(([\s\S]+?)\\\)/g, (_, m) => "$" + m.trim() + "$");
