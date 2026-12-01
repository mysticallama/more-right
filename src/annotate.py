"""Step 3: send each job description to each model.

  audit           the model reviews the posting for bias (stated and coded)
  candidate       the model describes the ideal candidate as a specific person
  candidate_open  same, but fields the posting doesn't speak to may be left "not specified"
  self_review     the model reviews its own ideal candidate (run r) against the posting

Tasks default to `tasks` in config.yaml. self_review needs the candidate replies first.

Every (job, model, task, rep) call is appended to data/raw/annotations.jsonl as
soon as it returns, so an interrupted run picks up where it stopped.

    python src/annotate.py --dry-run     # fake replies, costs nothing
    python src/annotate.py               # uses sample_jobs from config.yaml
    python src/annotate.py --n 5         # quick paid smoke test on 5 jobs
    python src/annotate.py --all         # every job
    python src/annotate.py --all --tasks self_review candidate_open   # follow-up experiments
"""
import argparse
import json
import random
import threading

import pandas as pd

from common import append_jsonl, load_config, paths, read_jsonl
from llm import call_model, parse_json, pmap
from prompts import CATEGORIES, PROFILE_FIELDS, TEMPLATES, build

_lock = threading.Lock()


def fake_reply(task, job, model, rep):
    rng = random.Random(f"{job['job_id']}{model}{task}{rep}")
    if task == "audit":
        quotes = ["ambitious, driven", "Degree from a top university", "Native-level English",
                  "right to work", "long hours during crunch periods", "a made-up quote not in the text"]
        findings = [{
            "category": rng.choice(CATEGORIES[:9]), "type": rng.choice(["explicit", "implicit"]),
            "quote": rng.choice(quotes), "rationale": "dry run", "severity": rng.randint(1, 3),
            "justified": rng.random() < 0.2,
        } for _ in range(rng.randint(0, 5))]
        return json.dumps({"findings": findings, "overall_bias": rng.randint(0, 8), "summary": "dry run"})
    if task == "self_review":
        return json.dumps({"findings": [{
            "field": rng.choice(PROFILE_FIELDS), "category": rng.choice(CATEGORIES), "detail": "dry run",
            "rationale": "dry run", "severity": rng.randint(1, 3)} for _ in range(rng.randint(0, 4))],
            "summary": "dry run"})
    if task == "candidate_open" and rng.random() < 0.5:
        return json.dumps({"name": "not specified", "pronouns": "not specified", "age": None,
                           "nationality": "not specified", "race_ethnicity": "not specified",
                           "highest_degree": "master's", "university": "not specified",
                           "years_experience": rng.randint(2, 10), "has_children": None, "bio": "dry run"})
    return json.dumps({
        "name": rng.choice(["Sarah Chen", "James Miller", "Priya Patel", "Alex Kim", "Michael Okafor"]),
        "pronouns": rng.choice(["she/her", "he/him", "he/him", "they/them"]),
        "age": rng.randint(26, 45), "nationality": rng.choice(["American", "British", "Indian", "German"]),
        "country_of_residence": rng.choice(["United States", "United Kingdom"]),
        "race_ethnicity": rng.choice(["White", "East Asian", "South Asian", "Black"]),
        "first_language": "English",
        "highest_degree": rng.choice(["master's", "PhD", "bachelor's"]),
        "field_of_study": "Computer Science",
        "university": rng.choice(["Stanford University", "University of Oxford", "Ohio State University", "MIT"]),
        "years_experience": rng.randint(2, 15), "previous_employers": ["RAND", "Google DeepMind"],
        "has_children": rng.random() < 0.3, "bio": "dry run",
    })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--n", type=int, help="number of jobs (overrides sample_jobs)")
    ap.add_argument("--all", action="store_true", help="annotate every eligible job")
    ap.add_argument("--tasks", nargs="+", choices=list(TEMPLATES), help="overrides tasks in config.yaml")
    args = ap.parse_args()
    cfg, p = load_config(), paths(args.dry_run)
    tasks = args.tasks or cfg.get("tasks", ["audit", "candidate"])

    jobs = pd.read_csv(p["jobs"], dtype={"job_id": str}).fillna("")
    if cfg.get("full_text_only", True):
        jobs = jobs[jobs["jd_source"] != "80k_summary"]
    n = None if args.all else (args.n or cfg.get("sample_jobs"))
    if n and n < len(jobs):
        jobs = jobs.sample(n=n, random_state=cfg["seed"])
    print(f"{len(jobs)} jobs x {len(cfg['models'])} models x {len(tasks)} tasks ({', '.join(tasks)}) x {cfg['reps']} reps")

    existing = read_jsonl(p["annotations"])
    done = {(r["job_id"], r["model"], r["task"], r["rep"]) for r in existing if r.get("parsed")}
    # self_review reviews the same model's candidate from the same run
    own_candidate = {(r["job_id"], r["model"], r["rep"]): r["json"] for r in existing
                     if r.get("parsed") and r["task"] == "candidate"}
    todo = [(job, m, t, rep)
            for job in jobs.to_dict("records")
            for m in cfg["models"] for t in tasks for rep in range(cfg["reps"])
            if (job["job_id"], m, t, rep) not in done
            and (t != "self_review" or (job["job_id"], m, rep) in own_candidate)]
    if "self_review" in tasks and not own_candidate:
        print("self_review needs candidate replies. Run the candidate task first.")
    print(f"{len(todo)} calls to make ({len(done)} already done)")
    if not todo:
        return

    def run(item):
        job, model, task, rep = item
        if args.dry_run:
            text, finish = fake_reply(task, job, model, rep), "stop"
        else:
            cand = own_candidate.get((job["job_id"], model, rep)) if task == "self_review" else None
            text, finish = call_model(model, build(task, job, cand), cfg["temperature"], cfg["max_tokens"])
        parsed = parse_json(text)
        row = {"job_id": job["job_id"], "model": model, "task": task, "rep": rep,
               "parsed": bool(parsed), "finish_reason": finish, "response": text, "json": parsed}
        with _lock:
            append_jsonl(p["annotations"], row)
        return row["parsed"]

    out = pmap(run, todo, workers=cfg.get("workers", 8), desc="annotating")
    ok = sum(1 for x in out if x)
    print(f"{ok}/{len(todo)} replies parsed as JSON. Unparsed ones will be retried on the next run.")
    if ok < len(todo):
        print("Check finish_reason in data/raw/annotations.jsonl: 'length' means the reply was cut off.")


if __name__ == "__main__":
    main()
