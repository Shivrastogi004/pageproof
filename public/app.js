const $ = s => document.querySelector(s), el = (tag, props = {}, ...kids) => { const n = Object.assign(document.createElement(tag), props); n.append(...kids); return n; };
const out = $('#out'), q = $('#q'), askBtn = $('#ask button');
const TRY = ['What is data poisoning?', 'Is following the AI risk framework mandatory?', 'How do attackers steal a model by asking it questions?', 'Why do chatbots state false things so confidently?', 'Who won the football world cup in 2022?'];
let about = null, hits = [], stream = null, facts = [], asked = '';
const ready = fetch('api/about').then(r => r.json()).then(a => { about = a; });

TRY.forEach(t => $('#tries').append(el('button', { type: 'button', textContent: t, onclick: () => ask(t) })));
q.addEventListener('input', () => { q.style.height = 'auto'; q.style.height = q.scrollHeight + 'px'; });
q.addEventListener('keydown', e => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); $('#ask').requestSubmit(); } });
$('#ask').addEventListener('submit', e => { e.preventDefault(); ask(q.value); });

// ---- the page on the right: find the lines that hold the quote and highlight them
function linesFor(hit, quote) {
  const at = quote ? hit.text.indexOf(quote) : -1; if (at < 0) return hit.boxes;
  return hit.boxes.filter((_, i) => { const start = i ? hit.ends[i - 1] : 0; return start < at + quote.length - 1 && hit.ends[i] > at + 1; });
}
function show(i, quote) {
  const hit = hits[i]; if (!hit || !about) return; const doc = about.docs[hit.doc], [w, h] = hit.size, src = `pages/${hit.doc}/${hit.page}.webp`;
  $('#ptitle').textContent = doc.title; $('#pwhere').textContent = `${doc.code}, PDF page ${hit.page}`; $('#plink').href = `${doc.url}`;
  [...$('#tabs').children].forEach((b, j) => b.setAttribute('aria-pressed', j === i));
  const img = $('#pimg'), paint = () => {
    const boxes = linesFor(hit, quote); $('#marks').replaceChildren(...boxes.map(([x0, y0, x1, y1], k) => { const m = el('i'); Object.assign(m.style, { left: `${x0 / w * 100}%`, top: `${y0 / h * 100}%`, width: `${(x1 - x0) / w * 100}%`, height: `${(y1 - y0) / h * 100}%`, animationDelay: `${k * 90}ms` }); return m; }));
    const sheet = $('.sheet'), first = $('#marks i'); if (first) sheet.scrollTop = Math.max(0, first.offsetTop - sheet.clientHeight * .3);
  };
  img.alt = `Page ${hit.page} of ${doc.title}`; if (img.getAttribute('src') === src && img.complete) paint(); else { $('#marks').replaceChildren(); img.onload = paint; img.src = src; }
}
function setHits(list) { hits = list; $('#tabs').replaceChildren(...list.map((h, i) => el('button', { type: 'button', textContent: `p. ${h.page}`, title: `${about.docs[h.doc].title}, page ${h.page}`, onclick: () => { mark(null); show(i); } }))); }
function mark(node) { out.querySelectorAll('.s.on').forEach(n => n.classList.remove('on')); node?.classList.add('on'); }
function proven(text, source, quote) {
  const doc = about.docs[hits[source].doc], b = el('button', { type: 'button', className: 's' }, el('span', { textContent: text }), el('small', { textContent: `${doc.title}, PDF page ${hits[source].page}` }));
  b.onclick = () => { mark(b); show(source, quote); if (innerWidth <= 900) $('.proof').scrollIntoView({ behavior: 'smooth' }); }; return b;
}
export const struck = (text, why) => el('div', { className: 'cut' }, el('s', { textContent: text }), el('small', { textContent: `Removed: ${why}` }));

// ---- asking
async function ask(text) {
  await ready; stream?.close(); asked = text = text.trim(); if (text.length < 3) return q.focus();
  document.body.classList.add('asked'); document.body.classList.remove('empty'); q.value = ''; q.style.height = 'auto'; q.placeholder = 'Ask another question'; askBtn.disabled = true; out.hidden = false; $('#marks').replaceChildren();
  const quotes = el('div'), plain = el('div'), meta = el('p', { className: 'meta', textContent: `Searching ${about.passages} passages.` }); out.replaceChildren(el('h2', { textContent: text }), quotes, plain, meta); let draft = null, n = 0;
  history.replaceState(null, '', '?q=' + encodeURIComponent(text));
  const t0 = performance.now(), stop = () => { stream.close(); askBtn.disabled = false; draft?.remove(); };
  stream = new EventSource('api/ask?q=' + encodeURIComponent(text));
  stream.onmessage = m => {
    const e = JSON.parse(m.data);
    if (e.type === 'sources') setHits(e.hits);
    else if (e.type === 'quotes') {
      facts = e.facts; const secs = ((performance.now() - t0) / 1000).toFixed(1); quotes.append(el('h3', { textContent: 'Word for word' }), ...e.quotes.map(x => proven(x.quote, x.source, x.quote))); quotes.querySelector('.s').click?.();
      meta.textContent = `Found in ${secs} seconds.`; if (about.writer) { plain.append(el('h3', { textContent: 'In plain words' }), draft = el('p', { className: 'draft' })); }
    } else if (e.type === 'draft') { if (draft) { draft.textContent += e.text; } }
    else if (e.type === 'sentence') { if (!plain.children.length) plain.append(el('h3', { textContent: 'In plain words' })); const node = e.ok ? proven(e.sentence, e.source, e.quote) : struck(e.sentence, e.reason); draft ? draft.before(node) : plain.append(node); if (draft) draft.textContent = ''; n++; }
    else if (e.type === 'refused') { stop(); document.body.classList.add('empty'); quotes.append(el('p', { className: 'no', textContent: e.text })); meta.textContent = `Searched ${about.passages} passages. The closest one wasn't close enough.`; }
    else if (e.type === 'done') { stop(); finish(plain, meta, e); }
  };
  stream.onerror = () => { stop(); if (!quotes.children.length) quotes.append(el('p', { className: 'no', textContent: 'The answer did not come through. Check your connection and ask again.' })); meta.textContent = ''; };
}
function finish(plain, meta, e) {
  if (e.writer) { if (!e.kept) plain.append(el('p', { className: 'meta', textContent: "Nothing the AI wrote could be proven, so trust the quotes above." })); meta.textContent = `${e.kept + e.dropped} sentence${e.kept + e.dropped === 1 ? '' : 's'} written, ${e.kept} proven, ${e.dropped} removed.`; }
  else import('./local.js').then(m => m.offer(plain, { question: asked, facts, hits, system: about.system, proven, struck, meta }));
}

// ---- test results
$('#how').onclick = async () => {
  await ready; const r = about.results, body = $('#tbody'); if (r) {
    const ways = Object.entries(r.retrieval), rows = el('div', { className: 'rows' });
    ways.forEach(([k, v]) => { const bar = el('i', { className: k.includes('used') ? 'win' : '' }, el('b')); bar.firstChild.style.width = v['hit@3'] * 100 + '%'; rows.append(el('span', { textContent: k[0].toUpperCase() + k.slice(1) }), bar, el('strong', { textContent: Math.round(v['hit@3'] * 100) + '%' })); });
    const fig = (n, t) => el('div', {}, el('b', { textContent: n }), t);
    body.replaceChildren(
      el('p', { textContent: `${r.questions} real questions, ${r.unanswerable} questions these documents can't answer, and 24 true or false claims. The right passage for each question was picked from the document text, never from this search.` }),
      el('h3', { textContent: 'Right passage in the top three' }), rows,
      el('h3', { textContent: 'Knowing when to say no' }), el('div', { className: 'pair' }, fig(r.refusal['refuses what it should'], 'unanswerable questions refused'), fig(r.refusal['answers what it should'], 'real questions answered')),
      el('h3', { textContent: 'Catching made-up sentences' }), el('div', { className: 'pair' }, fig(r.checking['false claims caught'], 'false claims caught'), fig(r.checking['true claims kept'], 'true claims kept')),
      el('p', { textContent: 'The test set is small, and the settings were chosen on part of it, so treat these as a guide rather than a guarantee.' }));
  }
  $('#tests').showModal(); $('#tests').scrollTop = 0;
};
$('#close').onclick = () => $('#tests').close();

// ---- a first page to look at, and shared links
ready.then(() => {
  const given = new URLSearchParams(location.search).get('q'); if (given) return ask(given);
  fetch('sample.json').then(r => r.json()).then(s => { if (!hits.length) { hits = [s.hit]; show(0, s.quote); } }).catch(() => {});
});
