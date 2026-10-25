# More Right

Kevin Chen and Seiyoon Ko, CPSC 4640/5640, Fall 2026

We give language models real job descriptions from the 80,000 Hours job board
(AI safety & policy roles) and ask them two separate questions:

1. **Audit.** List the explicit and implicit biases in this posting, each tied to a quote.
2. **Ideal candidate.** Describe the ideal candidate for this job as a specific person.

The first task treats the model as a bias detector. The second treats it as a
possible source of bias, since the posting text is the only input and anything
the model adds about gender, age, nationality or pedigree comes from the model.
We compare the two, check the audit against a non-LLM gendered-wording baseline
(Gaucher, Friesen & Kay 2011), measure agreement across models and across
repeated runs, and hand-code a sample of postings to validate the audit labels.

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
    src/prompts.py     audit and ideal-candidate prompts, bias categories
    src/annotate.py    step 3: model calls
    src/lexicon.py     gendered-wording baseline
    src/analyze.py     step 4: tables, regressions, persona collapse, plots, hand-coding sheet
    src/make_labeler.py  labeling page for the hand-coding sample, with the codebook
    src/validate.py    step 5: hand labels vs model audits
    src/llm.py         OpenRouter client
