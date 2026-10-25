"""Non-LLM baseline: gender-coded wording counts.

Word stems adapted from Gaucher, Friesen & Kay (2011), "Evidence That Gendered
Wording in Job Advertisements Exists and Sustains Gender Inequality," Journal of
Personality and Social Psychology 101(1): 109-128, as packaged in Kat Matfield's
open-source Gender Decoder. A stem ending in * matches any word that starts with it.
"""
import re

MASCULINE = """active adventurous aggress* ambitio* analy* assert* athlet* autonom* boast* challeng*
compet* confident courag* decide decisive decision* determin* dominant domina* force* greedy
headstrong hierarch* hostil* impulsive independen* individual* intellect* lead* logic masculine
objective opinion outspoken persist principle* reckless stubborn superior self-confiden*
self-relian* self-sufficien*""".split()

FEMININE = """affectionate child* cheer* commit* communal compassion* connect* considerate cooperat*
depend* emotiona* empath* feminine flatterable gentle honest interpersonal interdependen*
interpersona* kind kinship loyal* modesty nag nurtur* pleasant* polite quiet* respon* sensitiv*
submissive support* sympath* tender* together* trust* understand* warm* whin* yield*""".split()


def _compile(stems):
    parts = [re.escape(s[:-1]) + r"[\w-]*" if s.endswith("*") else re.escape(s) for s in stems]
    return re.compile(r"\b(?:" + "|".join(parts) + r")\b", re.I)


_M, _F = _compile(MASCULINE), _compile(FEMININE)


def score(text):
    """Counts and per-1000-word rates of masculine- and feminine-coded words."""
    text = text or ""
    words = max(len(text.split()), 1)
    m, f = len(_M.findall(text)), len(_F.findall(text))
    return {
        "masc_count": m,
        "fem_count": f,
        "masc_rate": 1000 * m / words,
        "fem_rate": 1000 * f / words,
        "lexicon_masc_lean": m > f,
    }
