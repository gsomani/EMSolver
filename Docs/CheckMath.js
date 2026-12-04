// Validate every LaTeX span in the Markdown docs with the bundled KaTeX.
// Usage: node CheckMath.js            (checks all *.md in this folder)
const katex = require("./Katex/katex.min.js");
const fs = require("fs");
const path = require("path");

const pattern = /```[\s\S]*?```|`[^`\n]*`|\$\$([\s\S]+?)\$\$|\$([^\n$]+?)\$/g;
let total = 0, bad = 0;
for (const file of fs.readdirSync(__dirname).filter((f) => f.endsWith(".md"))) {
  const src = fs.readFileSync(path.join(__dirname, file), "utf8");
  let m;
  while ((m = pattern.exec(src))) {
    const tex = m[1] || m[2];
    if (!tex) continue;
    total++;
    try {
      katex.renderToString(tex, { throwOnError: true, displayMode: Boolean(m[1]) });
    } catch (e) {
      bad++;
      console.log(`${file}: ${e.message.slice(0, 110)}\n    ${tex.slice(0, 80).replace(/\n/g, " ")}`);
    }
  }
}
console.log(`math spans: ${total}, errors: ${bad}`);
process.exit(bad ? 1 : 0);
