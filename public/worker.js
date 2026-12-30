// Runs the same two open models in the visitor's browser: one writes, one judges. Nothing is sent to a server.
import { AutoTokenizer, AutoModelForCausalLM, AutoModelForSequenceClassification, TextStreamer } from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1';
const WRITER = 'onnx-community/Qwen3-0.6B-ONNX', JUDGE = 'Xenova/nli-deberta-v3-xsmall', MIN_PROOF = 0.7, SPANS = 5;
let models; const sizes = {};
const progress = p => { if (p.status === 'progress' && p.total) { sizes[p.file] = [p.loaded, p.total]; const [a, b] = Object.values(sizes).reduce((s, x) => [s[0] + x[0], s[1] + x[1]], [0, 0]); postMessage({ type: 'progress', loaded: a, total: b }); } };
const load = () => models ??= Promise.all([
  AutoTokenizer.from_pretrained(WRITER), AutoModelForCausalLM.from_pretrained(WRITER, { dtype: 'q4f16', device: 'webgpu', progress_callback: progress }),
  AutoTokenizer.from_pretrained(JUDGE), AutoModelForSequenceClassification.from_pretrained(JUDGE, { dtype: 'q8', device: 'wasm', progress_callback: progress })]);

const split = t => t.split(/\s*[•▪●◦]\s*|(?<!\b(?:e\.g|i\.e|et al|etc|cf|vs|Fig|Sec|No|U\.S)\.)(?<=[.!?])["”)]?\s+(?=[A-Z“"([0-9])/).map(s => s?.trim()).filter(Boolean);
const NUM = Object.fromEntries('zero one two three four five six seven eight nine ten eleven twelve'.split(' ').map((w, i) => [w, String(i)]));
const numbers = t => { t = t.toLowerCase().replace(/\[\d+(?:,\s*\d+)*\]/g, ''); return new Set([...(t.match(/\d+(?:[.,]\d+)*/g) || []), ...(t.match(/[a-z]+/g) || []).filter(w => w in NUM && w !== 'one').map(w => NUM[w])]); };
const words = t => new Set((t.toLowerCase().match(/[a-z]{4,}/g) || []).map(w => w.replace(/(ing|ed|es|s)$/, '')));

async function check(sentence, spans, tok, judge) {
  const key = words(sentence); if (key.size < 2 || sentence.endsWith('?')) return { ok: false, reason: 'says nothing that can be checked' };
  const near = spans.map(s => ({ ...s, near: [...key].filter(w => s.words.has(w)).length / key.size - s.words.size / 2000 })).sort((a, b) => b.near - a.near).slice(0, SPANS);
  const { logits } = await judge(tok(near.map(s => s.text), { text_pair: near.map(() => sentence), padding: true, truncation: true }));
  let best = -1, proof = 0, against = 0;
  logits.tolist().forEach((z, i) => { const m = Math.max(...z), e = z.map(v => Math.exp(v - m)), t = e.reduce((a, b) => a + b); against = Math.max(against, e[0] / t); if (e[1] / t > proof) { proof = e[1] / t; best = i; } });
  if (proof < MIN_PROOF) return { ok: false, reason: against > 0.9 ? 'the source says otherwise' : 'no source sentence proves this' };
  const missing = [...numbers(sentence)].filter(n => !numbers(near[best].text).has(n));
  return missing.length ? { ok: false, reason: `the number ${missing.join(', ')} is not in the source` } : { ok: true, source: near[best].source, quote: near[best].text };
}

onmessage = async ({ data: { question, facts, hits, system } }) => {
  try {
    const [tok, writer, jtok, judge] = await load(); postMessage({ type: 'ready' });
    const spans = hits.flatMap((h, source) => { const s = split(h.text).filter(x => x.split(' ').length >= 4); return [...s, ...s.slice(1).map((b, i) => `${s[i]} ${b}`)].map(text => ({ source, text, words: words(text) })); });
    const chat = [{ role: 'system', content: system }, { role: 'user', content: `Facts:\n${facts.map(f => `- ${f}`).join('\n')}\n\nUsing only these facts, answer: ${question}` }];
    let text = ''; const input = tok.apply_chat_template(chat, { add_generation_prompt: true, return_dict: true, enable_thinking: false });
    await writer.generate({ ...input, max_new_tokens: 120, do_sample: false, repetition_penalty: 1.08, streamer: new TextStreamer(tok, { skip_prompt: true, skip_special_tokens: true, callback_function: t => { text += t; postMessage({ type: 'draft', text: t }); } }) });
    let kept = 0, dropped = 0; const said = new Set();
    for (const raw of text.split('\n').flatMap(split)) {
      const s = raw.replace(/^\s*(?:[-*•]|\d+[.)])\s*|\*\*/g, '').trim(); if (s.split(' ').length < 4 || !/[.!]["”)]?$/.test(s) || said.has(s)) continue; said.add(s);
      const c = await check(s, spans, jtok, judge); c.ok ? kept++ : dropped++; postMessage({ type: 'sentence', sentence: s, ...c });
    }
    postMessage({ type: 'done', kept, dropped });
  } catch (e) { models = undefined; postMessage({ type: 'error', message: String(e?.message || e) }); }
};
