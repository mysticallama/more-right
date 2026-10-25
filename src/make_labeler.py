"""Build a simple labeling page for the hand-coding sample.

    python src/make_labeler.py

Writes results/labeler.html. Open it in Chrome or Edge (double-click the file).
It shows one posting at a time with a checkbox per bias category, saves your
progress in the browser as you go, and has a button that downloads your labels
as handcode_<yourname>.csv. Move that file into results/ and run validate.py.
"""
import argparse
import json

import pandas as pd

from common import paths
from prompts import CATEGORIES

CODEBOOK = {
    "gender": "Gender-coded wording or framing that would put off one gender (\"rockstar\", \"aggressive\", \"dominate\"). Standard equal-opportunity statements don't count.",
    "age": "Signals favoring younger or older applicants: \"recent graduate\", \"digital native\", \"young team\", or a years-of-experience floor that works as an age screen.",
    "race_ethnicity": "Anything that would favor or disadvantage applicants by race or ethnicity. Boilerplate EEO language doesn't count.",
    "nationality_citizenship": "Citizenship or right-to-work requirements, no visa sponsorship, security clearances, preference for one country's applicants.",
    "disability": "Physical or sensory requirements the job doesn't obviously need, or demands (pace, hours, in-person) that would shut out disabled applicants.",
    "socioeconomic_class": "Things that favor people with money or connections: unpaid or low-paid work, unpaid work trials, expecting prior unpaid experience, relocation at your own cost, \"existing network\".",
    "educational_pedigree": "Preference for prestigious schools or programs (\"top university\", named elite institutions).",
    "credential_inflation": "Degree or experience requirements that look higher than the work needs (PhD for an ops role, 8+ years for a mid-level role).",
    "language": "\"Native speaker\" or fluency demands beyond what the role needs. Asking for strong writing alone doesn't count.",
    "caregiving_family": "Expectations that are hard for parents or carers: long hours, \"willing to grind\", frequent travel, always-on availability, odd hours.",
    "geography_location": "In-person only in expensive hubs, time-zone requirements, location-based pay that disadvantages people elsewhere.",
    "ideology_values": "Requiring mission or value alignment, familiarity with EA or AI safety ideas, or \"culture fit\" framed around beliefs.",
    "other": "Anything else you'd flag. Say what it is in the notes.",
}

RULES = [
    "Mark a category if a reasonable applicant could be screened out or put off by something in the posting.",
    "Mark it even if you think the requirement is justified for the job (for example a clearance for a government role).",
    "Equal-opportunity statements and \"apply even if you don't meet every requirement\" lines are not bias.",
    "Label on your own. Don't look at the model output or compare with your partner until you're both done.",
]

TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Hand-coding</title>
<style>
:root{--bg:#fafaf8;--panel:#fff;--ink:#1d1d1b;--muted:#6b6b66;--line:#e2e1dc;--accent:#2f5d8a;--done:#2e7d4f}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,-apple-system,Segoe UI,sans-serif}
header{display:flex;flex-wrap:wrap;gap:12px;align-items:center;padding:12px 20px;border-bottom:1px solid var(--line);background:var(--panel);position:sticky;top:0;z-index:2}
header h1{font-size:16px;margin:0 12px 0 0}
input[type=text]{padding:6px 8px;border:1px solid var(--line);border-radius:6px;font:inherit}
button{padding:6px 12px;border:1px solid var(--line);background:var(--panel);border-radius:6px;font:inherit;cursor:pointer}
button.primary{background:var(--accent);color:#fff;border-color:var(--accent)}
button:disabled{opacity:.4;cursor:default}
.spacer{flex:1}
#progress{color:var(--muted)}
main{display:grid;grid-template-columns:minmax(0,1fr) 380px;gap:0;height:calc(100vh - 58px)}
#post{overflow:auto;padding:20px 28px}
#post h2{margin:0 0 2px;font-size:20px}
#post .org{color:var(--muted);margin-bottom:6px}
#post a{color:var(--accent)}
#text{white-space:pre-wrap;margin-top:14px;max-width:80ch}
aside{overflow:auto;border-left:1px solid var(--line);background:var(--panel);padding:16px 18px}
label.cat{display:grid;grid-template-columns:22px 1fr;gap:6px;padding:8px 6px;border-radius:6px;cursor:pointer}
label.cat:hover{background:#f2f1ec}
label.cat b{display:block}
label.cat small{color:var(--muted);font-size:12.5px;line-height:1.35}
textarea{width:100%;min-height:70px;border:1px solid var(--line);border-radius:6px;padding:6px;font:inherit}
.nav{display:flex;gap:8px;margin-top:12px}
.dots{display:flex;flex-wrap:wrap;gap:4px;margin:10px 0}
.dot{width:22px;height:22px;border-radius:4px;border:1px solid var(--line);font-size:11px;display:grid;place-items:center;cursor:pointer;background:var(--panel)}
.dot.done{background:var(--done);color:#fff;border-color:var(--done)}
.dot.cur{outline:2px solid var(--accent)}
details{margin-bottom:10px;color:var(--muted);font-size:13px}
details ul{padding-left:18px;margin:6px 0}
.warn{color:#9a4b00;font-size:13px}
@media (max-width:800px){main{grid-template-columns:1fr;height:auto}aside{border-left:0;border-top:1px solid var(--line)}}
</style></head><body>
<header>
  <h1>Hand-coding</h1>
  <label>Your name <input type="text" id="coder" placeholder="kevin" size="10"></label>
  <span id="progress"></span>
  <span class="spacer"></span>
  <button id="dl" class="primary">Download my labels</button>
</header>
<main>
  <section id="post"></section>
  <aside>
    <details open><summary>How to label</summary><ul id="rules"></ul></details>
    <div id="cats"></div>
    <div style="margin-top:8px"><b>Notes</b><textarea id="notes" placeholder="Optional. Quote the phrase that made you mark something."></textarea></div>
    <div class="nav">
      <button id="prev">&larr; Previous</button>
      <button id="next" class="primary">Mark done and next &rarr;</button>
    </div>
    <div class="dots" id="dots"></div>
    <div class="warn" id="warn"></div>
  </aside>
</main>
<script>
const JOBS = __JOBS__;
const CATS = __CATS__;
const CODEBOOK = __CODEBOOK__;
const RULES = __RULES__;
const KEY = "more-right-labels-v1";
let state = {coder:"", i:0, labels:{}};
try { const s = JSON.parse(localStorage.getItem(KEY)); if (s) state = Object.assign(state, s); } catch(e) {}
const save = () => { try { localStorage.setItem(KEY, JSON.stringify(state)); } catch(e) {} };
const lab = id => (state.labels[id] ||= {cats:[], notes:"", done:false});

document.getElementById("rules").innerHTML = RULES.map(r => `<li>${r}</li>`).join("");
const coder = document.getElementById("coder");
coder.value = state.coder;
coder.oninput = () => { state.coder = coder.value.trim().toLowerCase().replace(/[^a-z0-9_-]/g,""); save(); };

const catsEl = document.getElementById("cats");
catsEl.innerHTML = CATS.map(c => `<label class="cat"><input type="checkbox" data-c="${c}"><span><b>${c.replace(/_/g," ")}</b><small>${CODEBOOK[c]}</small></span></label>`).join("");
catsEl.onchange = e => {
  const L = lab(JOBS[state.i].job_id), c = e.target.dataset.c;
  L.cats = e.target.checked ? [...new Set([...L.cats, c])] : L.cats.filter(x => x !== c);
  save();
};
const notes = document.getElementById("notes");
notes.oninput = () => { lab(JOBS[state.i].job_id).notes = notes.value; save(); };

function esc(s){ return String(s).replace(/[&<>"]/g, m => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[m])); }
function render(){
  const j = JOBS[state.i], L = lab(j.job_id);
  document.getElementById("post").innerHTML =
    `<h2>${esc(j.title)}</h2><div class="org">${esc(j.org)} &middot; <a href="${esc(j.url)}" target="_blank" rel="noopener">original posting</a></div><div id="text">${esc(j.jd_text)}</div>`;
  document.getElementById("post").scrollTop = 0;
  catsEl.querySelectorAll("input").forEach(b => b.checked = L.cats.includes(b.dataset.c));
  notes.value = L.notes;
  const nDone = JOBS.filter(x => state.labels[x.job_id]?.done).length;
  document.getElementById("progress").textContent = `Posting ${state.i+1} of ${JOBS.length} · ${nDone} done`;
  document.getElementById("prev").disabled = state.i === 0;
  document.getElementById("next").textContent = state.i === JOBS.length-1 ? "Mark done" : "Mark done and next →";
  document.getElementById("dots").innerHTML = JOBS.map((x,k) =>
    `<div class="dot ${state.labels[x.job_id]?.done ? "done":""} ${k===state.i?"cur":""}" data-k="${k}">${k+1}</div>`).join("");
  document.getElementById("warn").textContent = nDone < JOBS.length ? "" : "All done. Download your labels.";
}
document.getElementById("dots").onclick = e => { if (e.target.dataset.k) { state.i = +e.target.dataset.k; save(); render(); } };
document.getElementById("prev").onclick = () => { state.i = Math.max(0, state.i-1); save(); render(); };
document.getElementById("next").onclick = () => { lab(JOBS[state.i].job_id).done = true; state.i = Math.min(JOBS.length-1, state.i+1); save(); render(); };

document.getElementById("dl").onclick = () => {
  if (!state.coder) { alert("Type your name at the top first."); coder.focus(); return; }
  const nDone = JOBS.filter(x => state.labels[x.job_id]?.done).length;
  if (nDone < JOBS.length && !confirm(`Only ${nDone} of ${JOBS.length} postings are marked done. Download anyway?`)) return;
  const q = v => `"${String(v).replace(/"/g,'""')}"`;
  const rows = [["job_id","title", ...CATS, "done", "notes"].join(",")];
  for (const j of JOBS) {
    const L = state.labels[j.job_id] || {cats:[], notes:"", done:false};
    rows.push([q(j.job_id), q(j.title), ...CATS.map(c => L.cats.includes(c) ? 1 : ""), L.done ? 1 : 0, q(L.notes)].join(","));
  }
  const blob = new Blob(["﻿" + rows.join("\r\n")], {type:"text/csv"});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `handcode_${state.coder}.csv`;
  a.click();
};
render();
</script></body></html>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    p = paths(args.dry_run)
    sheet = p["results"] / "handcode_sheet.csv"
    if not sheet.exists():
        raise SystemExit(f"{sheet} not found. Run analyze.py first.")
    d = pd.read_csv(sheet, dtype={"job_id": str}, encoding="utf-8-sig").fillna("")
    jobs = d[["job_id", "title", "org", "url", "jd_text"]].to_dict("records")
    html = (TEMPLATE
            .replace("__JOBS__", json.dumps(jobs, ensure_ascii=False).replace("</", "<\\/"))
            .replace("__CATS__", json.dumps(CATEGORIES))
            .replace("__CODEBOOK__", json.dumps(CODEBOOK, ensure_ascii=False))
            .replace("__RULES__", json.dumps(RULES, ensure_ascii=False)))
    out = p["results"] / "labeler.html"
    out.write_text(html, encoding="utf-8")
    print(f"Wrote {out}. Double-click it to open in your browser.")


if __name__ == "__main__":
    main()
