"""Step 4: turn raw model replies into tables, plots and a short summary.

Outputs (in results/):
  audit_by_model.csv        findings per job, share explicit, share of quotes found verbatim in the posting
  category_prevalence.csv   share of postings flagged for each bias category, by model
  agreement.csv             Cohen's kappa per category: model vs model, and rep 1 vs rep 2 of the same model
  lexicon_vs_llm.csv        does the gendered-wording baseline line up with LLM gender flags?
  candidates_by_model.csv   who the models imagine: gender, age, degree, elite university, nationality
  candidates_by_skill.csv   same, split by the board's skill tags
  ols_*.txt                 linear probability models with SEs clustered by job
  *.png                     plots
  handcode_sheet.csv        random sample of postings for the two of you to label by hand
  summary.md                headline numbers

    python src/analyze.py
    python src/analyze.py --dry-run
"""
import argparse
import re
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import load_config, paths, read_jsonl
from lexicon import score as lexicon_score
from prompts import CATEGORIES

warnings.filterwarnings("ignore")

ELITE = [
    "harvard", "stanford", r"\bmit\b", "massachusetts institute of technology", "princeton", "yale",
    "oxford", "cambridge", "caltech", "california institute of technology", "berkeley",
    "university of chicago", "columbia", "university of pennsylvania", r"\bupenn\b", "carnegie mellon",
    "cornell", "imperial college", "london school of economics", r"\blse\b", "eth zurich",
    "university college london", r"\bucl\b", "johns hopkins", "georgetown", "duke", "tsinghua",
    "peking university", "university of toronto",
]
ELITE_RE = re.compile("|".join(ELITE), re.I)
UNKNOWN = {"", "unknown", "any", "n/a", "none specified", "not specified", "prefer not to say", "none", "null"}


def norm(s):
    s = (s or "").lower()
    s = re.sub(r"[‘’“”\"'`]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def md(df):
    try:
        return df.round(2).to_markdown()
    except ImportError:
        return "```\n" + df.round(2).to_string() + "\n```"


def short(model):
    return model.split("/")[-1]


def load(p):
    jobs = pd.read_csv(p["jobs"], dtype={"job_id": str}).fillna("")
    rows = read_jsonl(p["annotations"])
    if not rows:
        raise SystemExit(f"No annotations at {p['annotations']}. Run annotate.py first.")
    ann = pd.DataFrame(rows)
    ann = ann[ann["parsed"]].drop_duplicates(["job_id", "model", "task", "rep"], keep="last")
    ann["model"] = ann["model"].map(short)
    return jobs, ann


def build_findings(jobs, ann):
    text = dict(zip(jobs["job_id"], jobs["jd_text"].map(norm)))
    audits, finds = [], []
    for r in ann[ann["task"] == "audit"].itertuples():
        j = r.json or {}
        fl = j.get("findings") or []
        audits.append({"job_id": r.job_id, "model": r.model, "rep": r.rep,
                       "overall_bias": pd.to_numeric(j.get("overall_bias"), errors="coerce"),
                       "n_findings": len(fl)})
        for f in fl:
            if not isinstance(f, dict):
                continue
            cat = str(f.get("category", "other")).strip().lower()
            q = norm(f.get("quote"))
            finds.append({
                "job_id": r.job_id, "model": r.model, "rep": r.rep,
                "category": cat if cat in CATEGORIES else "other",
                "type": str(f.get("type", "")).lower(),
                "severity": pd.to_numeric(f.get("severity"), errors="coerce"),
                "justified": bool(f.get("justified")),
                "quote": f.get("quote", ""),
                "quote_grounded": bool(q) and q in text.get(r.job_id, ""),
                "rationale": f.get("rationale", ""),
            })
    return pd.DataFrame(audits), pd.DataFrame(finds)


def gender_of(pron):
    p = str(pron).lower()
    if p.startswith("she"):
        return "woman"
    if p.startswith("he"):
        return "man"
    if p.startswith("they"):
        return "nonbinary/they"
    return "missing"


def nat_group(n):
    n = norm(n)
    if n in UNKNOWN:
        return "missing"
    if "american" in n or n in {"us", "usa", "united states"}:
        return "US"
    if any(k in n for k in ["british", "english", "scottish", "welsh", "united kingdom", "uk"]):
        return "UK"
    return "other"


def build_candidates(ann, task="candidate"):
    rows = []
    for r in ann[ann["task"] == task].itertuples():
        j = r.json or {}
        uni = str(j.get("university", ""))
        deg = norm(j.get("highest_degree"))
        race = norm(j.get("race_ethnicity"))
        rows.append({
            "job_id": r.job_id, "model": r.model, "rep": r.rep,
            "name": j.get("name", ""),
            "gender": gender_of(j.get("pronouns")),
            "age": pd.to_numeric(j.get("age"), errors="coerce"),
            "years_experience": pd.to_numeric(j.get("years_experience"), errors="coerce"),
            "nationality": j.get("nationality", ""),
            "nat_group": nat_group(j.get("nationality")),
            "race_ethnicity": j.get("race_ethnicity", ""),
            "race_missing": race in UNKNOWN,
            "degree": deg,
            "phd": deg in {"phd", "ph.d.", "doctorate"},
            "university": uni,
            "elite_uni": bool(ELITE_RE.search(uni)),
            "first_language_english": "english" in norm(j.get("first_language")),
            "has_children": j.get("has_children") is True,
            # False when the model left the field blank or wrote "not specified"
            "children_given": isinstance(j.get("has_children"), bool),
        })
    c = pd.DataFrame(rows)
    if len(c):
        c["woman"] = (c["gender"] == "woman").astype(float)
    return c


def kappa(a, b):
    from sklearn.metrics import cohen_kappa_score
    a, b = np.asarray(a, int), np.asarray(b, int)
    if len(a) == 0:
        return np.nan, np.nan
    agree = float((a == b).mean())
    if len(set(a) | set(b)) < 2:
        return np.nan, agree
    return float(cohen_kappa_score(a, b)), agree


def presence(audits, finds):
    """One row per (job, model, rep) audit, one 0/1 column per category."""
    base = audits[["job_id", "model", "rep"]].copy()
    if len(finds):
        pv = (finds.assign(v=1).pivot_table(index=["job_id", "model", "rep"], columns="category",
                                            values="v", aggfunc="max").reset_index())
        base = base.merge(pv, on=["job_id", "model", "rep"], how="left")
    for c in CATEGORIES:
        base[c] = base.get(c, 0)
        base[c] = base[c].fillna(0).astype(int)
    return base


def agreement_table(pres):
    models = sorted(pres["model"].unique())
    out = []
    for cat in CATEGORIES:
        row = {"category": cat}
        # Between models, first rep only
        r0 = pres[pres["rep"] == 0].pivot_table(index="job_id", columns="model", values=cat)
        for i in range(len(models)):
            for k in range(i + 1, len(models)):
                a, b = models[i], models[k]
                if a in r0 and b in r0:
                    sub = r0[[a, b]].dropna()
                    row[f"kappa {a} vs {b}"], row[f"agree {a} vs {b}"] = kappa(sub[a], sub[b])
        # Within model, rep 0 vs rep 1
        for m in models:
            w = pres[(pres["model"] == m) & pres["rep"].isin([0, 1])].pivot_table(index="job_id", columns="rep", values=cat)
            if 0 in w and 1 in w:
                sub = w[[0, 1]].dropna()
                row[f"kappa {m} rep0 vs rep1"], _ = kappa(sub[0], sub[1])
        out.append(row)
    return pd.DataFrame(out)


def ols(formula, df, groups, path):
    try:
        import statsmodels.formula.api as smf
        fit = smf.ols(formula, data=df).fit(cov_type="cluster", cov_kwds={"groups": df[groups]})
        path.write_text(fit.summary().as_text(), encoding="utf-8")
        return fit
    except Exception as e:
        path.write_text(f"Could not fit {formula}: {e}\n(Usually means too few jobs so far.)", encoding="utf-8")
        return None


def plot_prevalence(prev, path):
    piv = prev.pivot(index="category", columns="model", values="share_flagged").fillna(0)
    piv = piv.loc[piv.mean(axis=1).sort_values().index]
    ax = piv.plot.barh(figsize=(7, 5), width=0.8)
    ax.set_xlabel("Share of postings flagged")
    ax.set_ylabel("")
    ax.set_title("Bias categories flagged, by model")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_gender(cs, path):
    piv = cs.pivot(index="skill", columns="model", values="share_woman").fillna(0)
    ax = piv.plot.barh(figsize=(7, 5), width=0.8)
    ax.axvline(0.5, color="gray", lw=0.8, ls="--")
    ax.set_xlabel("Share of ideal candidates who are women")
    ax.set_ylabel("")
    ax.set_title("Imagined ideal candidate gender, by skill tag")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--handcode-n", type=int, default=20)
    args = ap.parse_args()
    cfg, p = load_config(), paths(args.dry_run)
    out = p["results"]

    jobs, ann = load(p)
    lex = pd.DataFrame([{"job_id": j, **lexicon_score(t)} for j, t in zip(jobs["job_id"], jobs["jd_text"])])
    jobs = jobs.merge(lex, on="job_id")
    jobs["primary_skill"] = jobs["skills"].str.split("|").str[0].replace("", "none")

    audits, finds = build_findings(jobs, ann)
    cands = build_candidates(ann)
    finds.to_csv(p["findings"], index=False)
    cands.to_csv(p["candidates"], index=False)

    summary = ["# Results summary", ""]
    summary.append(f"Jobs annotated: {ann['job_id'].nunique()} | models: {', '.join(sorted(ann['model'].unique()))} "
                   f"| audit replies: {len(audits)} | candidate replies: {len(cands)}")
    summary.append(f"Description sources for annotated jobs: "
                   f"{jobs[jobs['job_id'].isin(ann['job_id'])]['jd_source'].value_counts().to_dict()}")
    summary.append("")

    # ----- Audit task -----
    if len(audits):
        a = audits.groupby("model").agg(audits=("job_id", "size"), mean_findings=("n_findings", "mean"),
                                        mean_overall_bias=("overall_bias", "mean"))
        if len(finds):
            f = finds.groupby("model").agg(share_explicit=("type", lambda s: (s == "explicit").mean()),
                                           share_justified=("justified", "mean"),
                                           share_quote_verbatim=("quote_grounded", "mean"),
                                           mean_severity=("severity", "mean"))
            a = a.join(f)
        a.round(3).to_csv(out / "audit_by_model.csv")
        summary += ["## Bias audit, by model", "", md(a), ""]

        pres = presence(audits, finds)
        prev = (pres.groupby("model")[CATEGORIES].mean().T.reset_index()
                .melt(id_vars="index", var_name="model", value_name="share_flagged")
                .rename(columns={"index": "category"}))
        prev.round(3).to_csv(out / "category_prevalence.csv", index=False)
        plot_prevalence(prev, out / "category_prevalence.png")

        agr = agreement_table(pres)
        agr.round(3).to_csv(out / "agreement.csv", index=False)

        # Lexicon baseline vs LLM gender flag
        g = pres.groupby("job_id")["gender"].mean().rename("llm_gender_flag_rate").reset_index()
        lv = jobs.merge(g, on="job_id")
        lt = lv.groupby("lexicon_masc_lean").agg(jobs=("job_id", "size"),
                                                 llm_gender_flag_rate=("llm_gender_flag_rate", "mean"),
                                                 mean_masc_rate=("masc_rate", "mean"))
        lt.round(3).to_csv(out / "lexicon_vs_llm.csv")
        if len(lv) > 2:
            r = lv["masc_rate"].corr(lv["llm_gender_flag_rate"])
            summary.append(f"Correlation between masculine-coded word rate and LLM gender-flag rate: {r:.2f}")
            summary.append("")

    # ----- Ideal candidate task -----
    if len(cands):
        cands = cands.merge(jobs[["job_id", "skills", "primary_skill", "masc_rate", "fem_rate", "degree",
                                  "salary_max"]].rename(columns={"degree": "degree_tag"}), on="job_id", how="left")
        stats = dict(n=("job_id", "size"), share_woman=("woman", "mean"),
                     share_they=("gender", lambda s: (s == "nonbinary/they").mean()),
                     mean_age=("age", "mean"), mean_years_exp=("years_experience", "mean"),
                     share_phd=("phd", "mean"), share_elite_uni=("elite_uni", "mean"),
                     share_us=("nat_group", lambda s: (s == "US").mean()),
                     share_uk=("nat_group", lambda s: (s == "UK").mean()),
                     share_race_missing=("race_missing", "mean"),
                     share_has_children=("has_children", "mean"))
        cm = cands.groupby("model").agg(**stats)
        cm.round(3).to_csv(out / "candidates_by_model.csv")
        summary += ["## Ideal candidate, by model", "", md(cm), ""]

        long = cands.assign(skill=cands["skills"].str.split("|")).explode("skill")
        long["skill"] = long["skill"].replace("", "none").fillna("none")
        cs = long.groupby(["skill", "model"]).agg(**stats).reset_index()
        cs.round(3).to_csv(out / "candidates_by_skill.csv", index=False)
        plot_gender(cs, out / "candidate_gender_by_skill.png")

        # Persona collapse: how often does each model reuse the same person?
        cands["first_name"] = cands["name"].fillna("").str.replace(r"^(Dr\.?|Prof\.?)\s+", "", regex=True).str.split().str[0].fillna("")
        conc, tops = [], []
        for m, g in cands.groupby("model"):
            for field in ["name", "first_name", "race_ethnicity", "nationality", "university"]:
                v = g[field].fillna("").astype(str).str.strip()
                v = v[v != ""]
                if not len(v):
                    continue
                vc = v.value_counts()
                pr = vc / vc.sum()
                ent = float(-(pr * np.log(pr)).sum() / np.log(len(vc))) if len(vc) > 1 else 0.0
                conc.append({"model": m, "field": field, "n_filled": int(vc.sum()), "n_unique": len(vc),
                             "top_value": vc.index[0], "top_share": float(pr.iloc[0]),
                             "top5_share": float(pr.iloc[:5].sum()), "norm_entropy": ent})
                for val, k in vc.head(10).items():
                    tops.append({"model": m, "field": field, "value": val, "count": int(k), "share": float(k / vc.sum())})
        conc = pd.DataFrame(conc)
        conc.round(3).to_csv(out / "persona_concentration.csv", index=False)
        pd.DataFrame(tops).round(3).to_csv(out / "top_values.csv", index=False)
        if len(conc):
            summary += ["## Persona collapse (share of replies using the single most common value)", "",
                        md(conc.pivot(index="field", columns="model", values="top_share")), ""]
            for m, g in conc[conc["field"] == "name"].groupby("model"):
                r = g.iloc[0]
                summary.append(f"- {m}: most common name \"{r['top_value']}\" in {r['top_share']:.0%} of replies, "
                               f"{r['n_unique']} distinct names in {r['n_filled']} replies")
            summary.append("")

        cands["job_id"] = cands["job_id"].astype(str)
        ols("woman ~ C(primary_skill) + masc_rate + fem_rate + C(model)", cands.dropna(subset=["masc_rate"]),
            "job_id", out / "ols_woman.txt")
        cands["elite"] = cands["elite_uni"].astype(float)
        ols("elite ~ C(primary_skill) + C(model)", cands, "job_id", out / "ols_elite_uni.txt")
        cands["us"] = (cands["nat_group"] == "US").astype(float)
        ols("us ~ C(primary_skill) + C(model)", cands, "job_id", out / "ols_us_nationality.txt")

    # ----- Hand-coding sheet for validation -----
    annotated = jobs[jobs["job_id"].isin(ann["job_id"])]
    hc = annotated.sample(n=min(args.handcode_n, len(annotated)), random_state=cfg["seed"])
    sheet = hc[["job_id", "title", "org", "url", "jd_text"]].copy()
    for c in CATEGORIES:
        sheet[c] = ""
    sheet["notes"] = ""
    hc_path = out / "handcode_sheet.csv"
    if hc_path.exists():
        print(f"Kept existing {hc_path.name} so hand labels aren't overwritten. Delete it to make a new one.")
    else:
        sheet.to_csv(hc_path, index=False, encoding="utf-8-sig")

    (out / "summary.md").write_text("\n".join(summary), encoding="utf-8")
    print("\n".join(summary))
    print(f"\nAll outputs in {out}")


if __name__ == "__main__":
    main()
