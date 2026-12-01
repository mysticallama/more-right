"""Extra analyses and figures for the written report.

    python src/report_extras.py

Run after analyze.py. Writes:
  results/job_dependence_gap.csv   within-job vs across-job match rates per attribute (report Section 6)
  report/figures/category_prevalence.pdf
  report/figures/job_dependence_gap.pdf
  report/figures/experience_inflation.pdf
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import ROOT, paths

COLORS = {"claude-haiku-5.5": "#c15f3c", "gpt-6-luna": "#4a6d8c"}
LABELS = {"gender": "gender", "first_name": "first name", "name": "full name", "race_ethnicity": "race/ethnicity",
          "nat_group": "nationality (US/UK/other)", "university": "university", "degree": "highest degree"}
BANDS = [("Entry-level", "Entry\n(0)", 0, 0.3), ("Junior (1-4 years experience)", "Junior\n(1-4)", 1, 4),
         ("Mid (5-9 years experience)", "Mid\n(5-9)", 5, 9), ("Senior (10+ years experience)", "Senior\n(10+)", 10, 22)]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def color(m):
    return COLORS.get(m, None)


def gap(g, field, rng, n_boot=300):
    """Within-job match rate (run 0 vs run 1 of the same job) minus across-job match rate
    (run 0 of one job vs run 1 of a different job), with a bootstrap CI over jobs."""
    g = g[["job_id", "rep", field]].dropna()
    g = g[g[field].astype(str).str.strip() != ""]
    w = g.pivot_table(index="job_id", columns="rep", values=field, aggfunc="first").dropna()
    if 0 not in w or 1 not in w:
        return None
    a = np.array(w[0].astype(str).tolist(), dtype=object)
    b = np.array(w[1].astype(str).tolist(), dtype=object)
    n = len(a)
    eq = np.equal.outer(a, b).astype(bool)
    within = float(np.mean(a == b))
    across = float((eq.sum() - np.trace(eq)) / (n * (n - 1)))
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        e = eq[np.ix_(idx, idx)]
        same = np.equal.outer(idx, idx)
        boots.append(np.diag(e).mean() - e[~same].mean())
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"jobs": n, "within": within, "across": across, "gap": within - across, "ci_lo": lo, "ci_hi": hi}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    p = paths(args.dry_run)
    figs = ROOT / "report" / "figures"
    figs.mkdir(parents=True, exist_ok=True)

    c = pd.read_csv(p["candidates"], dtype={"job_id": str})
    jobs = pd.read_csv(p["jobs"], dtype={"job_id": str})
    c["first_name"] = (c["name"].fillna("").str.replace(r"^(Dr\.?|Prof\.?)\s+", "", regex=True)
                       .str.split().str[0].fillna(""))
    models = sorted(c["model"].unique())

    # Job-dependence gap
    rng = np.random.default_rng(0)
    rows = []
    for m, g in c.groupby("model"):
        for f in LABELS:
            s = gap(g, f, rng)
            if s:
                rows.append({"model": m, "attribute": f, **s})
    d = pd.DataFrame(rows)
    d.round(3).to_csv(p["results"] / "job_dependence_gap.csv", index=False)
    print(d.round(3).to_string(index=False))

    order = [f for f in LABELS if f in set(d["attribute"])]
    fig, ax = plt.subplots(figsize=(6, 3.3))
    y = np.arange(len(order))
    for k, m in enumerate(models):
        s = d[d.model == m].set_index("attribute").loc[order]
        ax.errorbar(s["gap"], y + (k - (len(models) - 1) / 2) * 0.3,
                    xerr=[s["gap"] - s["ci_lo"], s["ci_hi"] - s["gap"]],
                    fmt="o", color=color(m), label=m, capsize=2, ms=4)
    ax.axvline(0, color="gray", lw=0.8, ls="--")
    ax.set_yticks(y)
    ax.set_yticklabels([LABELS[o] for o in order])
    ax.invert_yaxis()
    ax.set_xlabel(r"Job-dependence gap $\hat\Delta$ (within-job minus across-job match rate)")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(models))
    plt.tight_layout()
    plt.savefig(figs / "job_dependence_gap.pdf")
    plt.close()

    # Category prevalence
    prev = pd.read_csv(p["results"] / "category_prevalence.csv")
    piv = prev.pivot(index="category", columns="model", values="share_flagged")
    piv = piv.loc[piv.mean(axis=1).sort_values().index]
    fig, ax = plt.subplots(figsize=(6, 3.8))
    y = np.arange(len(piv))
    h = 0.8 / len(piv.columns)
    for k, m in enumerate(piv.columns):
        ax.barh(y + (k - (len(piv.columns) - 1) / 2) * h, piv[m], h, color=color(m), label=m)
    ax.set_yticks(y)
    ax.set_yticklabels([s.replace("_", " ") for s in piv.index])
    ax.set_xlabel("Share of postings flagged (averaged over runs)")
    ax.set_xlim(0, 1)
    ax.legend(frameon=False, loc="lower right")
    plt.tight_layout()
    plt.savefig(figs / "category_prevalence.pdf")
    plt.close()

    # Experience inflation
    c = c.merge(jobs[["job_id", "experience"]], on="job_id", how="left")
    # Only postings tagged with a single experience band, so the asked-for range is unambiguous
    # (the midterm used the first listed band, which counted "Junior|Mid" postings as junior).
    exp = c["experience"].fillna("")
    c["band"] = exp.where(~exp.str.contains(r"\|"), "")
    fig, ax = plt.subplots(figsize=(6, 3))
    x = np.arange(len(BANDS))
    for i, (_, _, lo, hi) in enumerate(BANDS):
        ax.add_patch(plt.Rectangle((i - 0.4, lo), 0.8, hi - lo, color="#e3e3e3", zorder=0, lw=0))
    for k, m in enumerate(models):
        s = c[c.model == m].groupby("band")["years_experience"].agg(["mean", "sem"])
        s = s.reindex([b for b, *_ in BANDS])
        ax.errorbar(x + (k - (len(models) - 1) / 2) * 0.25, s["mean"], yerr=1.96 * s["sem"],
                    fmt="o", color=color(m), label=m, capsize=2, ms=5)
    ns = [int((c[c.model == models[0]].band == b).sum()) for b, *_ in BANDS]
    ax.set_xticks(x)
    ax.set_xticklabels([f"{l}\nn={n}" for (_, l, *_), n in zip(BANDS, ns)])
    ax.set_ylabel("Candidate's years of experience")
    ax.set_ylim(0, 22)
    ax.legend(frameon=False, loc="upper left")
    plt.tight_layout()
    plt.savefig(figs / "experience_inflation.pdf")
    plt.close()
    print(f"Figures written to {figs}")


if __name__ == "__main__":
    main()
