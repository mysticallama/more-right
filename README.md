# More Right

Kevin Chen and Seiyoon Ko, CPSC 4640/5640, Fall 2026

**Research question.** When a language model reviews an AI safety or policy job posting
for bias, does it catch the biases that the same model brings to that posting when it
describes the ideal candidate?

We give language models real job descriptions from the 80,000 Hours job board and, in
separate calls, ask each model to:

1. **Review** the posting for bias (stated and coded), each finding tied to a quote.
2. **Describe the ideal candidate** for the job as a specific person.

The candidate is how we measure the model's own bias on a posting: the posting is the
only input, so anything the candidate has that the posting doesn't ask for (a gender, an
elite school, more experience than the posting's range) comes from the model. The review
is the model's own account of bias in the same posting. `link.py` lines the two up,
posting by posting, to see whether the review catches what the candidate adds.

Two follow-up tasks test this directly: `self_review` (the model reviews its own
candidate against the posting) and `candidate_open` (candidate fields are optional, to
check how much the forced fields drive the demographic results).

Results page: https://mysticallama.github.io/more-right/ (built by `make_site.py` into `docs/`).

## Setup (Windows, Anaconda Prompt)

    cd C:\Coding\more-right
    conda env create -f environment.yml
    conda activate more-right
    copy .env.example .env

Then open `.env` and paste your OpenRouter key after `OPENROUTER_API_KEY=`.

## Run

Test the whole pipeline for free first. Dry runs write to `data_dry/` and `results_dry/`.

    python src/collect.py --dry-run
    python src/fetch_jd.py --dry-run
    python src/annotate.py --dry-run
    python src/analyze.py --dry-run

Real run:

    python src/collect.py          # listings from the job board -> data/raw/listings.jsonl
    python src/fetch_jd.py         # full postings from Greenhouse, Lever, Ashby -> data/processed/jobs.csv
    python src/annotate.py --n 3   # small paid smoke test, check the replies look right
    python src/annotate.py         # sample_jobs from config.yaml (default 20)
    python src/analyze.py          # tables, plots, hand-coding sheet -> results/
    python src/link.py             # review vs candidate (the research question) -> results/blind_spots.csv
    python src/report_extras.py    # figures for the paper -> report/figures/
    python src/make_site.py        # results page -> docs/index.html

Follow-up experiments (after the main run):

    python src/annotate.py --all --tasks self_review candidate_open
    python src/link.py             # also writes results/self_review.csv and results/open_vs_forced.csv

Publish the results page: commit `docs/`, then on GitHub go to Settings > Pages >
Deploy from a branch, pick `master` and `/docs`.

Hand-label the validation sample, then score the models against your labels:

    python src/make_labeler.py     # -> results/labeler.html, open it in Chrome or Edge
    (each of you labels the 20 postings and clicks "Download my labels",
     then moves handcode_<name>.csv into results/)
    python src/validate.py         # -> results/validation.csv

`annotate.py` saves each reply as it arrives and skips finished calls, so you can
stop it and rerun it. Use `--all` to annotate every job with a full description.
`fetch_jd.py --html` also tries plain web pages for employers that don't use one
of the three applicant tracking systems; those descriptions are noisier.

## Data notes

- The board's own listing only has an 80k-written summary of about 70 words. We fetch
  the employer's full posting where it lives on Greenhouse, Lever or Ashby (about 40%
  of AI safety & policy listings in October 2026). Jobs without a full posting are kept
  in `jobs.csv` with `jd_source = 80k_summary` and skipped by `annotate.py` by default.
- Listings change daily. Every row records `collected_at`. Keep the raw files from the
  run you report.

## Files

    config.yaml        filters, models, sample size, reps
    src/collect.py     step 1: job board listings
    src/fetch_jd.py    step 2: full job descriptions
    src/prompts.py     review, ideal-candidate, open-candidate and self-review prompts, bias categories
    src/annotate.py    step 3: model calls
    src/lexicon.py     gendered-wording baseline
    src/analyze.py     step 4: tables, regressions, persona collapse, plots, hand-coding sheet
    src/make_labeler.py  labeling page for the hand-coding sample, with the codebook
    src/link.py        step 5: review vs candidate, self-review and open-field scoring
    src/report_extras.py  figures for the paper
    src/make_site.py   results page for GitHub Pages (docs/)
    src/validate.py    hand labels vs model reviews
    src/llm.py         OpenRouter client
