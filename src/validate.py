"""Step 5: compare your hand labels with the models' bias audits.

How to label:
  1. Each of you copies results/handcode_sheet.csv to results/handcode_<yourname>.csv
     (for example handcode_kevin.csv and handcode_seiyoon.csv).
  2. Read each posting and put 1 in every category column you think applies.
     Leave the rest blank (blank counts as 0). Label every row, without looking at the model output.
  3. Run:  python src/validate.py

A category counts as flagged by a model if it was flagged in at least half of that
model's repeated runs on the posting. With two coders, the human label is 1 if
either coder marked it (switch to --consensus both for a stricter version).

Outputs results/validation.csv: per category, kappa between the two coders,
and kappa, precision and recall of each model against the human label.
"""
import argparse

import numpy as np
import pandas as pd

from analyze import build_findings, kappa, load, presence
from common import load_config, paths
from prompts import CATEGORIES


def prf(pred, gold):
    pred, gold = np.asarray(pred, int), np.asarray(gold, int)
    tp = int(((pred == 1) & (gold == 1)).sum())
    p = tp / pred.sum() if pred.sum() else np.nan
    r = tp / gold.sum() if gold.sum() else np.nan
    return p, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--consensus", choices=["either", "both"], default="either")
    args = ap.parse_args()
    p = paths(args.dry_run)
    out = p["results"]

    files = sorted(f for f in out.glob("handcode_*.csv") if f.name != "handcode_sheet.csv")
    if not files:
        raise SystemExit("No labeled files yet. Copy results/handcode_sheet.csv to results/handcode_<name>.csv and fill it in.")
    coders = {}
    for f in files:
        d = pd.read_csv(f, dtype={"job_id": str}, encoding="utf-8-sig")
        for c in CATEGORIES:
            d[c] = pd.to_numeric(d.get(c), errors="coerce").fillna(0).clip(0, 1).astype(int)
        coders[f.stem.replace("handcode_", "")] = d.set_index("job_id")[CATEGORIES]
    names = list(coders)
    print(f"coders: {', '.join(names)}")

    common_ids = sorted(set.intersection(*(set(d.index) for d in coders.values())))
    stack = np.stack([coders[n].loc[common_ids].values for n in names])
    human = (stack.max(0) if args.consensus == "either" else stack.min(0))
    human = pd.DataFrame(human, index=common_ids, columns=CATEGORIES)

    jobs, ann = load(p)
    audits, finds = build_findings(jobs, ann)
    pres = presence(audits, finds)
    model_lab = (pres.groupby(["model", "job_id"])[CATEGORIES].mean() >= 0.5).astype(int)

    rows = []
    for c in CATEGORIES:
        row = {"category": c, "human_positive_rate": human[c].mean()}
        if len(names) >= 2:
            row[f"kappa {names[0]} vs {names[1]}"], row[f"agree {names[0]} vs {names[1]}"] = kappa(
                coders[names[0]].loc[common_ids, c], coders[names[1]].loc[common_ids, c])
        for m in model_lab.index.get_level_values(0).unique():
            ml = model_lab.loc[m]
            ids = [i for i in common_ids if i in ml.index]
            pred, gold = ml.loc[ids, c].values, human.loc[ids, c].values
            row[f"{m} kappa"], _ = kappa(pred, gold)
            row[f"{m} precision"], row[f"{m} recall"] = prf(pred, gold)
            row[f"{m} positive_rate"] = pred.mean() if len(pred) else np.nan
        rows.append(row)
    res = pd.DataFrame(rows)
    res.round(3).to_csv(out / "validation.csv", index=False)
    pd.set_option("display.width", 200)
    print(res.round(2).to_string(index=False))
    print(f"\n{len(common_ids)} postings labeled by every coder. Saved {out / 'validation.csv'}")


if __name__ == "__main__":
    main()
