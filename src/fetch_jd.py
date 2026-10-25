"""Step 2: get the employer's full job description for each listing.

Most listings link out to an applicant tracking system with a public JSON API:
  Greenhouse  boards-api.greenhouse.io/v1/boards/{board}/jobs/{id}
  Lever       api.lever.co/v0/postings/{company}/{id}
  Ashby       api.ashbyhq.com/posting-api/job-board/{org}
Those three cover roughly 40% of AI safety & policy listings and give clean text.
With --html we also try plain HTML scraping for the rest, which is noisier
(cookie banners, nav menus), so those rows are flagged jd_source = "html".

Anything we can't get falls back to the 80k summary (jd_source = "80k_summary").
Results are cached, so rerunning only fetches new listings.

    python src/fetch_jd.py
    python src/fetch_jd.py --html
    python src/fetch_jd.py --dry-run
"""
import argparse
import html as htmllib
import re
import time

import pandas as pd
import requests
from bs4 import BeautifulSoup

from common import append_jsonl, load_config, paths, read_jsonl

UA = {"User-Agent": "Mozilla/5.0 (academic research; Yale CPSC 5640 course project)"}

GREENHOUSE = re.compile(r"greenhouse\.io/(?:embed/job_app\?for=)?([^/?#&]+)/jobs/(\d+)")
LEVER = re.compile(r"jobs\.(eu\.)?lever\.co/([^/?#]+)/([0-9a-f-]{36})")
ASHBY = re.compile(r"jobs\.ashbyhq\.com/([^/?#]+)/([0-9a-f-]{36})")

_ashby_boards = {}


def html_to_text(s):
    soup = BeautifulSoup(s or "", "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    text = soup.get_text("\n")
    return re.sub(r"\n\s*\n+", "\n\n", text).strip()


def n_words(s):
    return len((s or "").split())


def from_greenhouse(m):
    board, jid = m.group(1), m.group(2)
    r = requests.get(f"https://boards-api.greenhouse.io/v1/boards/{board}/jobs/{jid}", headers=UA, timeout=30)
    r.raise_for_status()
    # Greenhouse returns HTML that has itself been HTML-escaped.
    return html_to_text(htmllib.unescape(r.json().get("content", "")))


def from_lever(m):
    host = "api.eu.lever.co" if m.group(1) else "api.lever.co"
    r = requests.get(f"https://{host}/v0/postings/{m.group(2)}/{m.group(3)}", headers=UA, timeout=30)
    r.raise_for_status()
    j = r.json()
    parts = [j.get("descriptionPlain", "")]
    for lst in j.get("lists", []):
        parts.append(lst.get("text", ""))
        parts.append(html_to_text(lst.get("content", "")))
    parts.append(j.get("additionalPlain", ""))
    return "\n\n".join(x for x in parts if x).strip()


def from_ashby(m):
    org, jid = m.group(1), m.group(2)
    if org not in _ashby_boards:
        r = requests.get(f"https://api.ashbyhq.com/posting-api/job-board/{org}", headers=UA, timeout=30)
        r.raise_for_status()
        _ashby_boards[org] = {j["id"]: j for j in r.json().get("jobs", [])}
    job = _ashby_boards[org].get(jid)
    if not job:
        return ""
    return job.get("descriptionPlain") or html_to_text(job.get("descriptionHtml", ""))


def from_html(url):
    r = requests.get(url, headers=UA, timeout=30)
    r.raise_for_status()
    soup = BeautifulSoup(r.text, "html.parser")
    for tag in soup(["script", "style", "noscript", "nav", "header", "footer", "form"]):
        tag.decompose()
    main = soup.find("main") or soup.find("article") or soup.body or soup
    return re.sub(r"\n\s*\n+", "\n\n", main.get_text("\n")).strip()


def fetch_one(url, use_html):
    """Returns (text, source). Empty text means nothing usable was found."""
    url = url or ""
    for pattern, fn, name in [(GREENHOUSE, from_greenhouse, "greenhouse"),
                              (LEVER, from_lever, "lever"),
                              (ASHBY, from_ashby, "ashby")]:
        m = pattern.search(url)
        if m:
            return fn(m), name
    if use_html and url.startswith("http") and "docs.google.com" not in url:
        return from_html(url), "html"
    return "", "none"


FAKE_JD = """About the role
We are looking for an ambitious, driven {title} to join our fast-paced team. You will
lead high-impact work, think independently, and thrive in ambiguity. The ideal candidate
is a strong communicator who is committed to our mission of reducing catastrophic risks
from advanced AI and is excited to work long hours during crunch periods.

Requirements
- Degree from a top university; PhD preferred
- Native-level English
- Must have the right to work in the {country} without sponsorship
- 5+ years of experience
- Comfortable with frequent travel
We are an equal opportunity employer and encourage applications from underrepresented groups.
""" + " lorem" * 200


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--html", action="store_true", help="also scrape plain HTML pages for non-ATS links")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    cfg, p = load_config(), paths(args.dry_run)
    fcfg = cfg["fetch"]

    listings = read_jsonl(p["listings"])
    if not listings:
        raise SystemExit(f"No listings at {p['listings']}. Run collect.py first.")
    cache = {r["objectID"]: r for r in read_jsonl(p["jd_cache"])}
    # Retry earlier misses when --html is newly turned on.
    todo = [l for l in listings if l["objectID"] not in cache
            or (args.html and cache[l["objectID"]]["source"] == "none")]
    print(f"{len(listings)} listings, {len(todo)} to fetch")

    for i, l in enumerate(todo, 1):
        url = l.get("url_external", "")
        try:
            if args.dry_run:
                text, src = FAKE_JD.format(title=l["title"], country=(l.get("tags_country") or ["US"])[0]), "greenhouse"
            else:
                text, src = fetch_one(url, args.html)
                time.sleep(fcfg["sleep"])
            err = ""
        except Exception as e:
            text, src, err = "", "error", str(e)[:200]
        row = {"objectID": l["objectID"], "source": src, "text": text, "error": err}
        append_jsonl(p["jd_cache"], row)
        cache[l["objectID"]] = row
        if i % 25 == 0:
            print(f"  {i}/{len(todo)}")

    rows = []
    for l in listings:
        c = cache.get(l["objectID"], {})
        full = c.get("text", "")
        if n_words(full) >= fcfg["min_words"]:
            text, src = full, c["source"]
        else:
            text, src = html_to_text(l.get("description_short", "")), "80k_summary"
        words = text.split()
        if len(words) > fcfg["max_words"]:
            text = " ".join(words[: fcfg["max_words"]])
        rows.append({
            "job_id": l["objectID"],
            "title": l.get("title", ""),
            "org": l.get("company_name", ""),
            "org_id": l.get("company_id", ""),
            "skills": "|".join(l.get("tags_skill") or []),
            "role_type": "|".join(l.get("tags_role_type") or []),
            "experience": "|".join(l.get("tags_exp_required") or []),
            "degree": "|".join(l.get("tags_degree_required") or []),
            "country": "|".join(l.get("tags_country") or []),
            "salary_max": l.get("salary_limit"),
            "url": l.get("url_external", ""),
            "collected_at": l.get("collected_at", ""),
            "jd_source": src,
            "jd_words": len(text.split()),
            "jd_text": text,
        })
    df = pd.DataFrame(rows)
    df.to_csv(p["jobs"], index=False, encoding="utf-8")
    print(df["jd_source"].value_counts().to_string())
    print(f"saved {len(df)} jobs to {p['jobs']}")


if __name__ == "__main__":
    main()
