const fs = require("node:fs");
const path = require("node:path");

const TOKEN_RE = /[a-z][a-z0-9']+/g;
const STOPWORDS = new Set([
  "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
  "he", "in", "is", "it", "its", "of", "on", "or", "that", "the", "to",
  "was", "were", "will", "with", "this", "these", "those", "about", "into",
  "over", "under", "through", "during", "what", "which", "who", "whom",
  "when", "where", "why", "how", "can", "could", "should", "would"
]);

function tokenize(text) {
  const words = (text.toLowerCase().match(TOKEN_RE) || []);
  return words.filter((w) => !STOPWORDS.has(w) && w.length > 1);
}

function splitChunks(text) {
  const paragraphs = text
    .split(/\n{2,}/)
    .map((p) => p.trim().replace(/\s+/g, " "))
    .filter((p) => p.length > 60);

  const chunks = [];
  for (const p of paragraphs) {
    if (p.length <= 420) {
      chunks.push(p);
      continue;
    }
    const sentences = p.split(/(?<=[.!?])\s+/);
    let current = "";
    for (const s of sentences) {
      if ((current + " " + s).trim().length > 420) {
        if (current.trim().length > 60) chunks.push(current.trim());
        current = s;
      } else {
        current = `${current} ${s}`.trim();
      }
    }
    if (current.trim().length > 60) chunks.push(current.trim());
  }
  return chunks;
}

function buildIndex() {
  const docsDir = path.join(process.cwd(), "data", "sample_docs");
  const files = fs.existsSync(docsDir)
    ? fs.readdirSync(docsDir).filter((f) => f.endsWith(".txt")).sort()
    : [];

  const chunks = [];
  for (const file of files) {
    const fullPath = path.join(docsDir, file);
    const text = fs.readFileSync(fullPath, "utf-8");
    const parts = splitChunks(text);
    for (const content of parts) {
      const tokens = tokenize(content);
      if (tokens.length < 8) continue;
      const tf = new Map();
      for (const t of tokens) tf.set(t, (tf.get(t) || 0) + 1);
      chunks.push({ source: file, content, tokens, tf, len: tokens.length });
    }
  }

  const df = new Map();
  for (const chunk of chunks) {
    for (const token of new Set(chunk.tokens)) {
      df.set(token, (df.get(token) || 0) + 1);
    }
  }

  const n = Math.max(chunks.length, 1);
  const idf = new Map();
  for (const [token, d] of df.entries()) {
    idf.set(token, Math.log((n + 1) / (d + 1)) + 1);
  }

  return { chunks, idf };
}

const INDEX = buildIndex();

function scoreChunk(queryTokens, chunk, idf) {
  let score = 0;
  for (const q of queryTokens) {
    const count = chunk.tf.get(q) || 0;
    if (!count) continue;
    const tf = count / chunk.len;
    const w = idf.get(q) || 1;
    score += tf * w;
  }
  return score;
}

function sentenceScore(sentence, queryTokens) {
  const toks = tokenize(sentence);
  if (toks.length === 0) return 0;
  let overlap = 0;
  for (const t of toks) {
    if (queryTokens.has(t)) overlap += 1;
  }
  return overlap / toks.length;
}

function composeAnswer(question, results) {
  if (results.length === 0) {
    return "I could not find a strong match in the uploaded healthcare notes. Try asking with more specific terms.";
  }

  const querySet = new Set(tokenize(question));
  const lead = results[0].content;
  const sentences = lead.split(/(?<=[.!?])\s+/).filter(Boolean);
  sentences.sort((a, b) => sentenceScore(b, querySet) - sentenceScore(a, querySet));
  const best = sentences.slice(0, 2).join(" ").trim();

  if (best.length > 0) return best;
  return results[0].content.slice(0, 320);
}

function topMatches(question, limit = 3) {
  const queryTokens = tokenize(question);
  if (queryTokens.length === 0) return [];

  const scored = [];
  for (const chunk of INDEX.chunks) {
    const s = scoreChunk(queryTokens, chunk, INDEX.idf);
    if (s > 0) {
      scored.push({ ...chunk, score: s });
    }
  }

  scored.sort((a, b) => b.score - a.score);
  return scored.slice(0, limit);
}

module.exports = async (req, res) => {
  if (req.method === "OPTIONS") {
    res.setHeader("Allow", "GET, POST, OPTIONS");
    return res.status(204).end();
  }

  if (req.method !== "GET" && req.method !== "POST") {
    return res.status(405).json({ error: "Method not allowed" });
  }

  const start = Date.now();
  const question =
    (req.method === "GET" ? req.query?.q : req.body?.question) || "";
  const cleaned = String(question).trim();

  if (!cleaned) {
    return res.status(400).json({ error: "Missing question" });
  }

  const results = topMatches(cleaned, 3);
  const answer = composeAnswer(cleaned, results);
  const sources = results.map((r) => ({
    source: r.source,
    score: r.score,
    snippet: r.content.slice(0, 220)
  }));

  return res.status(200).json({
    answer,
    sources,
    latency_ms: Date.now() - start
  });
};

