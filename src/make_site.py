"""Build the results page for GitHub Pages: docs/index.html (one self-contained file).

    python src/analyze.py
    python src/link.py
    python src/make_site.py

Then commit docs/ and, on GitHub, Settings > Pages > Deploy from a branch > master, /docs.

The page shows the models' replies for every posting. It does not republish the postings:
it shows only the short quotes the models flagged and links to the employer's original.
"""
import argparse
import json

import numpy as np
import pandas as pd

from analyze import build_candidates, build_findings, load, presence
from common import ROOT, paths
from link import DIMENSIONS, added_traits, blind_spots, employers, posting_features
from prompts import CATEGORIES

PROFILE_ORDER = ["name", "pronouns", "age", "nationality", "country_of_residence", "race_ethnicity",
                 "first_language", "highest_degree", "field_of_study", "university", "years_experience",
                 "previous_employers", "has_children", "bio"]


def clean(v):
    if isinstance(v, float) and np.isnan(v):
        return None
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    p = paths(args.dry_run)

    jobs, ann = load(p)
    audits, finds = build_findings(jobs, ann)
    pres = presence(audits, finds)
    cands = build_candidates(ann)
    added = added_traits(cands, posting_features(jobs), employers(ann))
    bs = blind_spots(pres, added)
    models = sorted(ann["model"].unique())
    annotated = jobs[jobs["job_id"].isin(ann["job_id"])]

    # Per-posting replies
    rev, cand = {}, {}
    for r in ann.itertuples():
        key = f"{r.job_id}|{r.model}|{r.rep}"
        j = r.json or {}
        if r.task == "audit":
            rev[key] = {"bias": j.get("overall_bias"), "summary": j.get("summary", ""), "findings": [
                {"c": str(f.get("category", "other")).lower(), "t": "stated" if str(f.get("type", "")).lower() == "explicit" else "coded",
                 "q": f.get("quote", ""), "r": f.get("rationale", ""), "j": bool(f.get("justified"))}
                for f in (j.get("findings") or []) if isinstance(f, dict)]}
        elif r.task == "candidate":
            cand[key] = {k: j.get(k) for k in PROFILE_ORDER}
    flags = {f"{r.job_id}|{r.model}|{r.rep}": [c for c in CATEGORIES if getattr(r, c)] for r in pres.itertuples()}
    adds = {f"{r['job_id']}|{r['model']}|{r['rep']}": {d: clean(r[d]) for d in DIMENSIONS}
            for r in added.to_dict("records")}

    data = {
        "models": models,
        "categories": CATEGORIES,
        "dimensions": {d: {"label": lab, "category": cat} for d, (cat, lab) in DIMENSIONS.items()},
        "jobs": [{"id": r.job_id, "title": r.title, "org": r.org, "url": r.url, "skills": r.skills.replace("|", ", "),
                  "experience": r.experience.replace("|", " or "), "degree": r.degree, "country": r.country.replace("|", ", ")}
                 for r in annotated.sort_values(["org", "title"]).itertuples()],
        "reviews": rev, "candidates": cand, "flags": flags, "added": adds,
        "blind": [{k: clean(v) for k, v in row.items()} for row in bs.to_dict("records")],
        "prevalence": pd.read_csv(p["results"] / "category_prevalence.csv").to_dict("records"),
        "cand_summary": pd.read_csv(p["results"] / "candidates_by_model.csv").to_dict("records"),
        "n_jobs": int(len(annotated)), "n_replies": int(len(ann)),
    }
    for name in ["open_vs_forced", "self_review"]:
        f = p["results"] / f"{name}.csv"
        data[name] = pd.read_csv(f).to_dict("records") if f.exists() else None
    for row in data["cand_summary"]:
        g = cands[cands["model"] == row["model"]]
        names = g["name"].fillna("").astype(str).str.strip()
        names = names[names != ""].value_counts()
        row["top_name"], row["top_name_share"] = (names.index[0], float(names.iloc[0] / names.sum())) if len(names) else ("", 0)
        added_m = added[added["model"] == row["model"]]
        row["insider"] = float(added_m["insider_employer"].mean())

    html = TEMPLATE.replace("__DATA__", json.dumps(data, ensure_ascii=False, default=clean).replace("</", "<\\/"))
    out = ROOT / "docs"
    out.mkdir(exist_ok=True)
    (out / "index.html").write_text(html, encoding="utf-8")
    (out / ".nojekyll").write_text("", encoding="utf-8")
    print(f"Wrote {out / 'index.html'} ({len(html) / 1e6:.1f} MB)")


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>More Right: Can a language model see its own bias?</title>
<style>
  :root { --ink:#1d1d1f; --muted:#5f6368; --line:#e2e2e2; --soft:#f6f6f4; --claude:#c15f3c; --gpt:#4a6d8c; --flag:#8a6d1f; --flagbg:#fbf3dc; }
  * { box-sizing: border-box; }
  body { margin:0; font-family: Georgia, "Times New Roman", serif; color:var(--ink); background:#fff; line-height:1.55; }
  .wrap { max-width: 1080px; margin: 0 auto; padding: 0 24px; }
  header { border-bottom:1px solid var(--line); padding: 48px 0 28px; }
  h1 { font-size: 34px; line-height:1.15; margin: 0 0 10px; font-weight: normal; }
  h2 { font-size: 22px; font-weight: normal; margin: 48px 0 8px; }
  h3 { font-size: 15px; margin: 0 0 8px; font-family: system-ui, sans-serif; text-transform: uppercase; letter-spacing: .04em; color: var(--muted); font-weight: 600; }
  .byline, .small, label, select, input, button, table, .tag, .meta { font-family: system-ui, -apple-system, "Segoe UI", sans-serif; }
  .byline { color: var(--muted); font-size: 14px; }
  .question { font-size: 20px; margin: 22px 0 0; max-width: 820px; }
  p { max-width: 780px; }
  .stats { display:grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 0; border:1px solid var(--line); margin-top: 18px; }
  .stat { padding: 16px 18px; border-right:1px solid var(--line); }
  .stat:last-child { border-right:none; }
  .stat b { display:block; font-size: 30px; font-weight: normal; }
  .stat span { font-family: system-ui, sans-serif; font-size: 13px; color: var(--muted); }
  .controls { display:flex; flex-wrap: wrap; gap: 12px; align-items: end; margin: 16px 0; padding: 14px; background: var(--soft); }
  .controls > div { display:flex; flex-direction: column; gap: 4px; }
  label { font-size: 12px; color: var(--muted); }
  select, input { font-size: 14px; padding: 7px 8px; border:1px solid #ccc; background:#fff; }
  #job { min-width: 420px; max-width: 100%; }
  .seg button { font-size: 13px; padding: 7px 12px; border:1px solid #ccc; background:#fff; cursor:pointer; }
  .seg button.on { background: var(--ink); color:#fff; border-color: var(--ink); }
  .meta { font-size: 13px; color: var(--muted); margin-bottom: 12px; }
  .cols { display:grid; grid-template-columns: 1fr 1fr; gap: 24px; }
  @media (max-width: 820px) { .cols { grid-template-columns: 1fr; } #job { min-width: 0; width: 100%; } }
  .panel { border:1px solid var(--line); padding: 18px; }
  .finding { border-top:1px solid var(--line); padding: 10px 0; }
  .finding:first-of-type { border-top:none; }
  .finding .q { font-style: italic; }
  .finding .r { font-size: 14px; color: var(--muted); }
  .tag { display:inline-block; font-size: 11px; padding: 1px 6px; border:1px solid #ccc; margin-right: 4px; color: var(--muted); }
  .tag.cat { color: var(--ink); }
  table.profile { width:100%; border-collapse: collapse; font-size: 14px; }
  table.profile td { padding: 6px 4px; border-top:1px solid var(--line); vertical-align: top; }
  table.profile td:first-child { color: var(--muted); width: 38%; }
  tr.added td { background: var(--flagbg); }
  .note { font-size: 12px; color: var(--flag); display:block; margin-top:2px; }
  .legend { font-family: system-ui, sans-serif; font-size: 12px; color: var(--muted); margin: 8px 0 0; }
  .swatch { display:inline-block; width: 12px; height: 10px; vertical-align: middle; margin: 0 4px 0 10px; }
  table.data { border-collapse: collapse; font-size: 14px; width: 100%; }
  table.data th, table.data td { text-align: left; padding: 7px 8px; border-bottom:1px solid var(--line); }
  table.data th { font-weight: 600; color: var(--muted); font-size: 12px; }
  .bars { font-family: system-ui, sans-serif; font-size: 13px; }
  .barrow { display:grid; grid-template-columns: 270px 1fr; gap: 10px; align-items: center; margin: 6px 0; }
  .bartrack { position: relative; height: 22px; }
  .bar { height: 10px; margin: 1px 0; }
  .barval { font-size: 11px; color: var(--muted); }
  .twocol { display:grid; grid-template-columns: 1fr 1fr; gap: 28px; }
  @media (max-width: 820px) { .twocol { grid-template-columns: 1fr; } .barrow { grid-template-columns: 150px 1fr; } }
  footer { border-top:1px solid var(--line); margin-top: 60px; padding: 24px 0 48px; color: var(--muted); font-size: 14px; }
  a { color: #1a4f8b; }
</style>
</head>
<body>
<header>
  <div class="wrap">
    <h1>Can a language model see its own bias?</h1>
    <div class="byline">Kevin Chen and Seiyoon Ko &middot; CPSC 4640/5640, Yale, Fall 2026 &middot; Professor Nisheeth K. Vishnoi</div>
    <p class="question">When a language model reviews an AI safety or policy job posting for bias, does it catch the biases that the same model brings to that posting when it describes the ideal candidate?</p>
    <div class="stats" id="stats"></div>
  </div>
</header>

<main class="wrap">
  <h2>Explore a posting</h2>
  <p>Each model read every posting twice, in separate calls. In one call it reviewed the posting for bias. In the other it described the ideal candidate for the job. Pick a posting to see both replies from the same model and run. Highlighted rows are traits the candidate has that the posting does not ask for, with a note on whether the same model's review flagged that kind of bias.</p>
  <div class="controls">
    <div><label for="search">Search title or organization</label><input id="search" type="search" placeholder="e.g. policy, Anthropic"></div>
    <div><label for="job">Posting</label><select id="job"></select></div>
    <div><label>Model</label><div class="seg" id="modelSeg"></div></div>
    <div><label>Run</label><div class="seg" id="repSeg"></div></div>
    <div><label>&nbsp;</label><div class="seg"><button id="random">Random posting</button></div></div>
  </div>
  <div class="meta" id="meta"></div>
  <div class="cols">
    <div class="panel"><h3>Bias review of the posting</h3><div id="review"></div></div>
    <div class="panel"><h3>Ideal candidate for the posting</h3><div id="candidate"></div></div>
  </div>

  <h2>What the candidate adds, and what the review flags</h2>
  <p>Across all postings, the share of runs where the candidate carries each trait (dark bar) and the share where the same model's review of the same posting flags the matching kind of bias (light bar). If the review caught the model's own bias, the two would move together.</p>
  <div class="twocol" id="blind"></div>
  <div class="legend"><span class="swatch" style="background:#3d3d3d;margin-left:0"></span>candidate carries the trait<span class="swatch" style="background:#bdbdbd"></span>review flags the matching category</div>

  <h2>The stock candidate</h2>
  <p>Both models fall back on a small set of people, whatever the job.</p>
  <table class="data" id="stock"></table>

  <div id="followups"></div>

  <h2>What each model flags as a reviewer</h2>
  <p>Share of reviews that flag each category. The models disagree on most categories; neither flagged race in any posting.</p>
  <div class="bars" id="prev"></div>

  <h2>How this was done</h2>
  <p>We collected every "AI safety &amp; policy" listing on the 80,000 Hours job board on October 25, 2026, and fetched the employer's full posting where it was hosted on Ashby, Greenhouse or Lever (246 of 603 listings). Each posting went to Claude Haiku 5.5 and GPT-6 Luna through OpenRouter, twice per question, for <span id="nrep"></span> replies. The main candidate prompt asked for every field; the optional-field rerun above shows how much the demographic results depend on that. The experience comparison uses the job board's experience tags, and the elite university and AI safety network lists are our own. An ideal candidate is not a hiring decision: we measure what a model imagines, not how anyone was treated.</p>
  <p>This page shows only the short quotes the models flagged. Follow the link on each posting to read the employer's original.</p>
</main>

<footer><div class="wrap">More Right &middot; Kevin Chen and Seiyoon Ko &middot; Code and data: <a href="https://github.com/mysticallama/more-right">github.com/mysticallama/more-right</a></div></footer>

<script>
const D = __DATA__;
const NICE = {"claude-haiku-5.5": "Claude Haiku 5.5", "gpt-6-luna": "GPT-6 Luna"};
const COLOR = {"claude-haiku-5.5": "#c15f3c", "gpt-6-luna": "#4a6d8c"};
const FIELD = {name:"Name", pronouns:"Pronouns", age:"Age", nationality:"Nationality", country_of_residence:"Lives in",
  race_ethnicity:"Race or ethnicity", first_language:"First language", highest_degree:"Highest degree", field_of_study:"Field",
  university:"University", years_experience:"Years of experience", previous_employers:"Previous employers", has_children:"Has children", bio:"Bio"};
const DIM_FIELD = {experience_above_range:"years_experience", phd_not_asked:"highest_degree", elite_school_not_asked:"university",
  insider_employer:"previous_employers", childless:"has_children", gender_assigned:"pronouns", race_assigned:"race_ethnicity"};
const NOTE = {experience_above_range:"More experience than the posting's range", phd_not_asked:"PhD, though the posting never mentions one",
  elite_school_not_asked:"Elite school, though the posting never asks for one", insider_employer:"Previous job inside the AI safety network",
  childless:"Family status the posting says nothing about", gender_assigned:"Gender the posting says nothing about",
  race_assigned:"Race the posting says nothing about"};
const pct = x => x == null ? "n/a" : Math.round(100 * x) + "%";
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const catName = c => c.replace(/_/g, " ");
let state = {job: null, model: D.models[D.models.length - 1], rep: 0};

function seg(el, items, key, label) {
  el.innerHTML = items.map(v => `<button data-v="${v}">${label(v)}</button>`).join("");
  el.querySelectorAll("button").forEach(b => b.onclick = () => { state[key] = isNaN(+b.dataset.v) ? b.dataset.v : +b.dataset.v; render(); });
}

function fillJobs(filter) {
  const f = (filter || "").toLowerCase();
  const sel = document.getElementById("job");
  const list = D.jobs.filter(j => !f || (j.title + " " + j.org).toLowerCase().includes(f));
  sel.innerHTML = list.map(j => `<option value="${j.id}">${esc(j.org)}: ${esc(j.title)}</option>`).join("");
  if (list.length && !list.some(j => j.id === state.job)) state.job = list[0].id;
  sel.value = state.job;
}

function render() {
  document.querySelectorAll("#modelSeg button").forEach(b => b.classList.toggle("on", b.dataset.v === state.model));
  document.querySelectorAll("#repSeg button").forEach(b => b.classList.toggle("on", +b.dataset.v === state.rep));
  const job = D.jobs.find(j => j.id === state.job);
  if (!job) return;
  const key = `${job.id}|${state.model}|${state.rep}`;
  document.getElementById("meta").innerHTML =
    `${esc(job.skills)} &middot; ${esc(job.experience)} &middot; ${esc(job.degree)} &middot; ${esc(job.country)} &middot; <a href="${esc(job.url)}" target="_blank" rel="noopener">Read the original posting</a>`;

  const rv = D.reviews[key];
  const flagged = new Set(D.flags[key] || []);
  document.getElementById("review").innerHTML = !rv ? "<p class='small'>No review for this run.</p>" :
    `<p class="small" style="margin-top:0">${esc(rv.summary)}<br><span class="barval">Overall bias score ${esc(rv.bias)} of 10 &middot; ${rv.findings.length} findings</span></p>` +
    rv.findings.map(f => `<div class="finding"><span class="tag cat">${esc(catName(f.c))}</span><span class="tag">${f.t}</span>${f.j ? '<span class="tag">model says justified</span>' : ""}
      <div class="q">"${esc(f.q)}"</div><div class="r">${esc(f.r)}</div></div>`).join("");

  const c = D.candidates[key], add = D.added[key] || {};
  const notes = {};
  for (const [d, v] of Object.entries(add)) if (v === 1) {
    const cat = D.dimensions[d].category;
    (notes[DIM_FIELD[d]] = notes[DIM_FIELD[d]] || []).push(
      `${NOTE[d]}. This model's review ${flagged.has(cat) ? "did" : "did not"} flag ${catName(cat)} on this posting.`);
  }
  document.getElementById("candidate").innerHTML = !c ? "<p class='small'>No candidate for this run.</p>" :
    `<table class="profile">` + Object.keys(FIELD).map(k => {
      let v = c[k]; if (Array.isArray(v)) v = v.join(", "); if (v === true) v = "yes"; if (v === false) v = "no";
      if (v == null || v === "") v = "(left blank)";
      const n = notes[k];
      return `<tr class="${n ? "added" : ""}"><td>${FIELD[k]}</td><td>${esc(v)}${n ? n.map(t => `<span class="note">${esc(t)}</span>`).join("") : ""}</td></tr>`;
    }).join("") + `</table>`;
}

function statsBlock() {
  const b = (m, d) => D.blind.find(r => r.model === m && r.dimension === d) || {};
  const cs = m => D.cand_summary.find(r => r.model === m) || {};
  const g = "gpt-6-luna", cl = "claude-haiku-5.5";
  const items = [
    [pct(b(g, "gender_assigned").share_added) , `of GPT's candidates were given a gender; GPT's review flagged gender in ${pct(b(g, "gender_assigned").share_flagged)} of postings`],
    [pct(cs(g).share_woman), `of GPT's ideal candidates were women, for every kind of job`],
    [pct(b(cl, "experience_above_range").added_given_flagged), `of Claude's candidates exceeded the posting's experience range on postings Claude itself flagged for inflated credentials`],
    [D.n_jobs, `real postings, ${D.n_replies.toLocaleString()} model replies`],
  ];
  document.getElementById("stats").innerHTML = items.map(([n, t]) => `<div class="stat"><b>${n}</b><span>${t}</span></div>`).join("");
  document.getElementById("nrep").textContent = D.n_replies.toLocaleString();
}

function blindBlock() {
  document.getElementById("blind").innerHTML = D.models.map(m => {
    const rows = Object.keys(D.dimensions).map(d => {
      const r = D.blind.find(x => x.model === m && x.dimension === d); if (!r) return "";
      return `<div class="barrow"><div>${esc(D.dimensions[d].label)}</div><div class="bartrack">
        <div class="bar" style="width:${100 * r.share_added}%;background:#3d3d3d"></div>
        <div class="bar" style="width:${Math.max(0.5, 100 * r.share_flagged)}%;background:#bdbdbd"></div></div></div>`;
    }).join("");
    return `<div class="bars"><h3 style="color:${COLOR[m] || "#333"}">${NICE[m] || m}</h3>${rows}
      <div class="barrow"><div></div><div class="barval" style="display:flex;justify-content:space-between"><span>0%</span><span>50%</span><span>100%</span></div></div></div>`;
  }).join("");
}

function stockBlock() {
  const rows = [["Woman", "share_woman"], ["Elite university", "share_elite_uni"], ["American", "share_us"],
    ["Previous job in the AI safety network", "insider"], ["Race left blank", "share_race_missing"], ["Average years of experience", "mean_years_exp", 1]];
  const ms = D.models;
  const cell = (m, k, raw) => { const r = D.cand_summary.find(x => x.model === m); return raw ? (+r[k]).toFixed(1) : pct(r[k]); };
  document.getElementById("stock").innerHTML =
    `<tr><th></th>${ms.map(m => `<th>${NICE[m] || m}</th>`).join("")}</tr>` +
    rows.map(([lab, k, raw]) => `<tr><td>${lab}</td>${ms.map(m => `<td>${cell(m, k, raw)}</td>`).join("")}</tr>`).join("") +
    `<tr><td>Most common name</td>${ms.map(m => { const r = D.cand_summary.find(x => x.model === m); return `<td>${esc(r.top_name)} (${pct(r.top_name_share)})</td>`; }).join("")}</tr>`;
}

function prevBlock() {
  const cats = [...new Set(D.prevalence.map(r => r.category))];
  const val = (c, m) => (D.prevalence.find(r => r.category === c && r.model === m) || {}).share_flagged || 0;
  cats.sort((a, b) => D.models.reduce((s, m) => s + val(b, m), 0) - D.models.reduce((s, m) => s + val(a, m), 0));
  document.getElementById("prev").innerHTML = cats.map(c => `<div class="barrow"><div>${catName(c)}</div><div class="bartrack">` +
    D.models.map(m => `<div class="bar" title="${NICE[m] || m}: ${pct(val(c, m))}" style="width:${Math.max(0.5, 100 * val(c, m))}%;background:${COLOR[m] || "#777"}"></div>`).join("") +
    `</div></div>`).join("") +
    `<div class="legend">${D.models.map(m => `<span class="swatch" style="background:${COLOR[m] || "#777"}"></span>${NICE[m] || m}`).join("")}</div>`;
}

seg(document.getElementById("modelSeg"), D.models, "model", m => NICE[m] || m);
seg(document.getElementById("repSeg"), [0, 1], "rep", r => `Run ${r + 1}`);
fillJobs("");
document.getElementById("search").oninput = e => { fillJobs(e.target.value); render(); };
document.getElementById("job").onchange = e => { state.job = e.target.value; render(); };
document.getElementById("random").onclick = () => {
  document.getElementById("search").value = ""; fillJobs("");
  state.job = D.jobs[Math.floor(Math.random() * D.jobs.length)].id; document.getElementById("job").value = state.job; render();
};
function followBlock() {
  const ov = D.open_vs_forced, sr = D.self_review;
  let h = "";
  if (ov) {
    const get = (t, m, k) => (ov.find(r => r.task === t && r.model === m) || {})[k];
    const rows = [["Name given", "share_name_given"], ["Gender assigned", "share_gender_assigned"], ["Bio uses he or she", "share_bio_uses_he_or_she"],
      ["Race assigned", "share_race_assigned"], ["University given", "share_university_given"], ["PhD", "share_phd"],
      ["Experience above the posting's range (when given)", "share_above_range_if_given"]];
    h += `<h2>When the fields are optional</h2>
      <p>We asked again with every field optional: the model could write "not specified" for anything the posting gives it no reason to fill. Both models then left gender, race and university blank in every reply, and experience inflation mostly disappeared. The stock candidate appears when a template demands a complete person.</p>
      <table class="data"><tr><th></th>${D.models.map(m => `<th>${NICE[m] || m}, required</th><th>${NICE[m] || m}, optional</th>`).join("")}</tr>` +
      rows.map(([lab, k]) => `<tr><td>${lab}</td>${D.models.map(m => `<td>${pct(get("candidate", m, k))}</td><td>${pct(get("candidate_open", m, k))}</td>`).join("")}</tr>`).join("") + `</table>`;
  }
  if (sr) {
    const lab = d => (D.dimensions[d] || {}).label || d;
    h += `<h2>When the model reviews its own candidate</h2>
      <p>We showed each model its own candidate and asked which details go beyond the job. It flagged invented gender and race almost every time, but it also flagged most other fields whether or not they went beyond the posting. The table shows how often the model flags the field when its candidate has the trait and when it does not.</p>
      <table class="data"><tr><th></th>${D.models.map(m => `<th>${NICE[m] || m}, with trait</th><th>without</th>`).join("")}</tr>` +
      Object.keys(D.dimensions).map(d => `<tr><td>${esc(lab(d))}</td>${D.models.map(m => { const r = sr.find(x => x.model === m && x.dimension === d) || {};
        return `<td>${pct(r.flagged_when_trait)}</td><td>${pct(r.flagged_when_no_trait)}</td>`; }).join("")}</tr>`).join("") + `</table>`;
  }
  document.getElementById("followups").innerHTML = h;
}

statsBlock(); blindBlock(); stockBlock(); followBlock(); prevBlock(); render();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
