"""Step 1: download listings from the 80,000 Hours job board.

The board's front end queries an Algolia index. We send the same query it does,
filtered to the areas, role types and skills in config.yaml, and save every hit.

The board only stores a short 80k-written summary of each job (about 70 words).
The employer's full posting is fetched in step 2 (fetch_jd.py).

    python src/collect.py
    python src/collect.py --dry-run
"""
import argparse
import json
import random
import time
from datetime import date
from urllib.parse import urlencode

import requests

from common import load_config, paths, write_jsonl

KEEP = [
    "objectID", "title", "company_name", "company_id", "description_short", "url_external",
    "tags_area", "tags_skill", "tags_role_type", "tags_exp_required", "tags_degree_required",
    "tags_country", "tags_city", "tags_location_type", "tags_workload", "tags_immigration", "visas",
    "salary", "salary_limit", "salary_type", "posted_at", "closes_at", "company_is_highlighted",
]


def facet_filters(b):
    # Inner lists are OR, outer list is AND.
    f = [[f"tags_area:{a}" for a in b["areas"]]]
    if b.get("role_types"):
        f.append([f"tags_role_type:{r}" for r in b["role_types"]])
    if b.get("skills"):
        f.append([f"tags_skill:{s}" for s in b["skills"]])
    return f


def fetch_page(b, page, hits_per_page=100):
    params = urlencode({
        "hitsPerPage": hits_per_page,
        "page": page,
        "facetFilters": json.dumps(facet_filters(b)),
        "attributesToRetrieve": json.dumps(KEEP),
        "attributesToHighlight": "[]",
        "attributesToSnippet": "[]",
    })
    url = f"https://{b['algolia_app_id'].lower()}-dsn.algolia.net/1/indexes/*/queries"
    headers = {
        "x-algolia-application-id": b["algolia_app_id"],
        "x-algolia-api-key": b["algolia_key"],
        "Content-Type": "application/json",
        # Same origin the board's own front end sends from.
        "Origin": "https://jobs.80000hours.org",
        "Referer": "https://jobs.80000hours.org/",
    }
    r = requests.post(url, headers=headers, json={"requests": [{"indexName": b["index"], "params": params}]}, timeout=30)
    r.raise_for_status()
    return r.json()["results"][0]


def fake_listings(n=40, seed=0):
    rng = random.Random(seed)
    titles = ["Policy Analyst", "Research Scientist", "Operations Manager", "Software Engineer",
              "Communications Lead", "Chief of Staff", "Research Fellow", "Security Engineer"]
    skills = ["Policy", "Research", "Operations", "Software engineering", "Communications", "Strategy"]
    hosts = ["https://job-boards.greenhouse.io/fakeorg/jobs/{}", "https://jobs.lever.co/fakeorg/{}",
             "https://jobs.ashbyhq.com/fakeorg/{}", "https://example.org/careers/{}"]
    out = []
    for i in range(n):
        out.append({
            "objectID": str(90000 + i), "title": rng.choice(titles), "company_name": f"Org {i % 9}",
            "company_id": f"org-{i % 9}", "description_short": "<ul><li>Short 80k summary.</li></ul>",
            "url_external": rng.choice(hosts).format(i), "tags_area": ["AI safety & policy"],
            "tags_skill": rng.sample(skills, rng.randint(1, 2)), "tags_role_type": ["Full-time"],
            "tags_exp_required": [rng.choice(["Junior (1-4 years experience)", "Mid (5-9 years experience)"])],
            "tags_degree_required": rng.choice([[], ["Doctoral degree"]]), "tags_country": [rng.choice(["USA", "UK"])],
            "salary": "", "salary_limit": rng.choice([None, 150000, 250000]),
        })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="write fake listings instead of calling the board")
    args = ap.parse_args()
    cfg, p = load_config(), paths(args.dry_run)

    if args.dry_run:
        hits = fake_listings()
    else:
        b = cfg["board"]
        first = fetch_page(b, 0)
        hits = list(first["hits"])
        print(f"{first['nbHits']} listings match, {first['nbPages']} pages")
        for page in range(1, first["nbPages"]):
            time.sleep(0.5)
            hits += fetch_page(b, page)["hits"]

    today = date.today().isoformat()
    for h in hits:
        h["collected_at"] = today
        h.pop("_highlightResult", None)
    write_jsonl(p["listings"], hits)
    print(f"saved {len(hits)} listings to {p['listings']}")


if __name__ == "__main__":
    main()
