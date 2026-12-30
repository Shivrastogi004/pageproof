// Offers to write the answer with a small open model inside the visitor's browser.
let worker = null, loaded = false;
const make = (tag, props = {}, ...kids) => { const n = Object.assign(document.createElement(tag), props); n.append(...kids); return n; };
const MB = n => Math.round(n / 1048576);

export async function offer(box, job) {
  if (loaded) return start(box, job);
  const gpu = await navigator.gpu?.requestAdapter().catch(() => null); if (!gpu?.features.has('shader-f16')) return;   // quotes alone are a complete answer
  const card = make('div', { className: 'local' }), go = make('button', { type: 'button', textContent: 'Write it in plain words' });
  card.append(make('p', { textContent: 'A small open model, Qwen3 0.6B, can turn these quotes into plain words on your own device. It downloads about 650 MB once.' }), go);
  go.onclick = () => { card.replaceChildren(make('p', { textContent: 'Starting the download.' }), make('progress', { max: 1, value: 0 })); start(box, job, card); };
  box.append(card);
}
function start(box, job, card) {
  worker ??= new Worker('worker.js', { type: 'module' }); const draft = make('p', { className: 'draft' });
  worker.onmessage = ({ data: e }) => {
    if (e.type === 'progress' && card) { card.firstChild.textContent = `Downloading ${MB(e.loaded)} of ${MB(e.total)} MB.`; card.lastChild.value = e.loaded / e.total; }
    else if (e.type === 'ready') { loaded = true; card?.remove(); box.append(make('h3', { textContent: 'In plain words' }), draft); }
    else if (e.type === 'draft') draft.textContent += e.text;
    else if (e.type === 'sentence') draft.before(e.ok ? job.proven(e.sentence, e.source, e.quote) : job.struck(e.sentence, e.reason));
    else if (e.type === 'done') { draft.remove(); const n = e.kept + e.dropped; job.meta.textContent = `${n} sentence${n === 1 ? '' : 's'} written, ${e.kept} proven, ${e.dropped} removed.`; }
    else if (e.type === 'error') { console.warn(e.message); draft.remove(); card?.replaceChildren(make('p', { textContent: "The model couldn't run on this device. The quotes above are the full answer." })); }
  };
  worker.postMessage({ question: job.question, facts: job.facts, hits: job.hits, system: job.system });
}
