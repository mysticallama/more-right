"""OpenRouter client, JSON parsing, and a parallel map."""
import json
import os
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor

from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()
_client = None


def client():
    global _client
    if _client is None:
        from openai import OpenAI
        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise SystemExit("OPENROUTER_API_KEY is missing. Copy .env.example to .env and paste your key.")
        _client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=key)
    return _client


def call_model(model, prompt, temperature=1.0, max_tokens=8000, retries=4):
    """One user-turn chat completion. Returns (reply text, finish_reason).
    finish_reason "length" means the reply was cut off by max_tokens."""
    last_err = None
    for attempt in range(retries):
        try:
            kw = dict(model=model, messages=[{"role": "user", "content": prompt}], max_tokens=max_tokens)
            if temperature is not None:
                kw["temperature"] = temperature
            r = client().chat.completions.create(**kw)
            ch = r.choices[0]
            return (ch.message.content or ""), (ch.finish_reason or "")
        except Exception as e:
            last_err = e
            # Some models only accept their default temperature.
            if "temperature" in str(e).lower() and temperature is not None:
                temperature = None
                continue
            time.sleep(2 ** attempt + random.random())
    raise last_err


def parse_json(s):
    """Pull the first {...} block out of a reply. Returns {} if there isn't a valid one."""
    s = s or ""
    s = re.sub(r"^```(?:json)?|```$", "", s.strip(), flags=re.M)
    m = re.search(r"\{.*\}", s, re.S)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return {}


def pmap(fn, items, workers=8, desc=None):
    """Parallel map. Failures are printed and come back as None."""
    def safe(x):
        try:
            return fn(x)
        except Exception as e:
            print(f"failed: {e}")
            return None
    with ThreadPoolExecutor(workers) as ex:
        return list(tqdm(ex.map(safe, items), total=len(items), desc=desc))
