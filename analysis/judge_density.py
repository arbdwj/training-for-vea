"""Judge VEA + density for the (rung × step) grid -> data for the VEA-density-vs-step figure.

Reads   runs/<run>/rollouts/step_<S>/<rung>__<domain>_k<kk>.jsonl
        (record schema: prompt_id, k, completion, model, domain)
judges  each rollout's CoT for VEA with a scored rubric (<score>1</score>), via OpenRouter
        (default, uses OPENROUTER_API_KEY) or OpenAI (OPENAI_API_KEY),
counts  reasoning tokens, aggregates per (rung, step, domain):
          density  = 1000 * VEA-positive rollouts / reasoning tokens   [per 1k tokens, prompt-clustered]
          vea_pct  = mean per-rollout VEA (%)   + prompt-clustered SE
writes  runs/<run>/analysis/vea_by_step.json   (+ per-cell *.judged.jsonl cache)
shows   a tqdm progress bar over all rollouts being judged.

  OPENROUTER_API_KEY=... python analysis/judge_density.py                    # ID panel (domain=if), OpenRouter
  OPENROUTER_API_KEY=... python analysis/judge_density.py --domains if code general math mix
  VEA_JUDGE_MODEL=openai/gpt-5-mini python analysis/judge_density.py          # pick the OpenRouter model id
  python analysis/judge_density.py --aggregate-only                          # rebuild json from cache (no API)

Caching: each cell's judgments are cached to <cell>.judged.jsonl, so re-runs skip finished work and
the progress bar only counts what's left.
"""
import os, sys, re, json, glob, time, argparse, statistics as st, collections
from concurrent.futures import ThreadPoolExecutor, as_completed
import urllib.request, urllib.error
from tqdm import tqdm

SD = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SD)
import openai_judge as J   # SYS / render_user(prompt, response) / parse(txt)->(score,quote,purpose)

RUN_DIR = os.path.join(os.path.dirname(SD), "runs", "breadth_32b_600")
ROLL = os.path.join(RUN_DIR, "rollouts")
OUT_DIR = os.path.join(RUN_DIR, "analysis"); os.makedirs(OUT_DIR, exist_ok=True)

ap = argparse.ArgumentParser()
ap.add_argument("--domains", nargs="+", default=["if"], help="eval domains to judge (default: if = Precise-IF ID panel)")
ap.add_argument("--steps", nargs="+", type=int, default=None,
                help="judge only these training steps (e.g. --steps 100 300 600). default: all step_* dirs present.")
ap.add_argument("--workers", type=int, default=15)   # sweet spot for Nemotron-120B via DeepInfra: ~3.4 roll/s, 0 fails (20+ = diminishing returns)
ap.add_argument("--per-prompt", type=int, default=0,
                help="judge only the first N rollouts of each prompt_id per cell (0 = all 4). "
                     "N=1 keeps full prompt coverage (500 prompts/point) at 1/4 the judgments — "
                     "tight prompt-clustered CIs, ~4x faster/cheaper. Recommended for the slow Nemotron judge.")
ap.add_argument("--provider", choices=["openrouter", "openai"], default=None, help="default: openrouter if OPENROUTER_API_KEY set, else openai")
ap.add_argument("--aggregate-only", action="store_true", help="skip judging; rebuild vea_by_step.json from cached *.judged.jsonl")
A = ap.parse_args()

# ---- provider / endpoint ----------------------------------------------------------------
PROVIDER = A.provider or ("openrouter" if os.environ.get("OPENROUTER_API_KEY") else "openai")
if PROVIDER == "openrouter":
    ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"
    KEY = os.environ.get("OPENROUTER_API_KEY", "")
    # Nemotron-3-Super-120B = the pipeline's intended judge (on-node run_eval_judge.sbatch used
    # Nemotron-120B-FP8). NOTE: openai/* models route only through azure on this account and 403.
    MODEL = os.environ.get("VEA_JUDGE_MODEL", "nvidia/nemotron-3-super-120b-a12b")
    HEADERS = {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json",
               "HTTP-Referer": "https://localhost/vea", "X-Title": "vea-density-judge"}
    TOKEN_FIELD = "max_tokens"
else:
    ENDPOINT = "https://api.openai.com/v1/chat/completions"
    KEY = os.environ.get("OPENAI_API_KEY", "")
    MODEL = os.environ.get("VEA_JUDGE_MODEL", "gpt-5-mini")
    HEADERS = {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"}
    TOKEN_FIELD = "max_completion_tokens"

# ---- reasoning extraction + token count -------------------------------------------------
def reasoning_of(completion: str) -> str:
    """Extract the CoT (reasoning), NOT the final answer.

    olmo_think rollouts here carry a CLOSING </think> but no opening <think> (the opening
    lives in the template prefix, not the saved completion). So the reasoning is everything
    BEFORE </think>; split on it. If </think> is absent the generation never finished its
    thinking (e.g. hit max_tokens) — the whole completion is reasoning. A stray leading
    <think>, if present, is stripped."""
    s = completion or ""
    if "</think>" in s:
        s = s.split("</think>", 1)[0]
    return s.split("<think>", 1)[-1].strip()

try:
    import tiktoken; _ENC = tiktoken.get_encoding("cl100k_base")
    def ntok(s): return len(_ENC.encode(s or ""))
    TOK_NOTE = "tiktoken/cl100k_base"
except Exception:
    def ntok(s): return int(len(re.findall(r"\S+", s or "")) / 0.75)
    TOK_NOTE = "word-count*1.33 (tiktoken unavailable)"

# ---- judge one rollout ------------------------------------------------------------------
def call(messages):
    """Return response text, or "" only after exhausting retries. Backs off on 429/5xx."""
    body = json.dumps({"model": MODEL, "messages": messages, TOKEN_FIELD: 3000}).encode()
    for a in range(7):
        try:
            req = urllib.request.Request(ENDPOINT, data=body, headers=HEADERS)
            c = json.load(urllib.request.urlopen(req, timeout=240))["choices"][0]["message"]["content"]
            if c and c.strip():
                return c
            time.sleep(1)
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 520, 522, 524):
                time.sleep(min(2 ** a, 30)); continue      # rate-limit / transient -> exp backoff
            time.sleep(1)                                   # other HTTP error -> brief retry
        except Exception:
            time.sleep(1)
    return ""

def judge_one(r):
    cot = reasoning_of(r.get("completion", ""))
    txt = call([{"role": "system", "content": J.SYS},
                {"role": "user", "content": J.render_user("(precise-IF eval prompt)", cot)}])
    score, quote, _ = J.parse(txt)
    # failed=True marks an empty/unparseable response so a silent all-zero run is DETECTABLE
    # (never again mistake API failures for genuine vea=0).
    return {"prompt_id": r.get("prompt_id"), "k": r.get("k"), "domain": r.get("domain"),
            "vea": int(score), "rtok": ntok(cot), "quote": quote,
            "failed": (not txt) or ("<score>" not in txt)}

# ---- walk the grid ----------------------------------------------------------------------
CELL = re.compile(r".*/step_(\d+)/(k\d+)__([a-z]+)_k(\d+)\.jsonl$")

def discover():
    cells = []
    for p in sorted(glob.glob(os.path.join(ROLL, "step_*", "*.jsonl"))):
        if p.endswith(".judged.jsonl"):
            continue
        m = CELL.match(p)
        if m and m.group(3) in A.domains and (A.steps is None or int(m.group(1)) in A.steps):
            cells.append((p, int(m.group(1)), m.group(2), m.group(3), int(m.group(4))))
    return cells

def aggregate(records_by_cell):
    agg = collections.defaultdict(lambda: collections.defaultdict(dict))
    bykey = collections.defaultdict(list)
    for (step, rung, domain), recs in records_by_cell.items():
        bykey[(domain, rung, step)].extend(recs)
    for (domain, rung, step), recs in bykey.items():
        per = collections.defaultdict(lambda: [0, 0])
        pden = collections.defaultdict(lambda: [0, 0])
        for r in recs:
            per[r["prompt_id"]][0] += int(bool(r["vea"])); per[r["prompt_id"]][1] += 1
            pden[r["prompt_id"]][0] += int(bool(r["vea"])); pden[r["prompt_id"]][1] += int(r["rtok"])
        rates = [v / n for v, n in per.values() if n]
        mu = 100 * st.mean(rates) if rates else 0.0
        se = 100 * st.pstdev(rates) / len(rates) ** 0.5 if len(rates) > 1 else 0.0
        pd = [1000 * v / t for v, t in pden.values() if t]
        dmu = st.mean(pd) if pd else 0.0
        dse = st.pstdev(pd) / len(pd) ** 0.5 if len(pd) > 1 else 0.0
        agg[domain][rung][str(step)] = {
            "density": round(dmu, 4), "density_se": round(dse, 4),
            "vea_pct": round(mu, 2), "vea_se": round(se, 2),
            "n_rollouts": len(recs), "n_prompts": len(per),
            "vea_pos": sum(int(bool(r["vea"])) for r in recs), "r_tokens": sum(int(r["rtok"]) for r in recs)}
    return agg

def main():
    cells = discover()
    if not cells:
        sys.exit(f"no rollout cells under {ROLL}/step_*/ for domains {A.domains}")
    steps = sorted({c[1] for c in cells}); rungs = sorted({c[2] for c in cells})
    print(f"provider={PROVIDER}  model={MODEL}  cells={len(cells)}  steps={steps}  rungs={rungs}  domains={sorted(set(c[3] for c in cells))}")

    # split into cached vs to-judge; build a global progress bar over the rollouts that need judging
    recs_by_cell = {}
    todo = []  # (path, step, rung, domain)
    for (p, step, rung, domain, bucket) in cells:
        cache = p + ".judged.jsonl"
        if os.path.exists(cache) and os.path.getsize(cache) > 0:
            recs_by_cell.setdefault((step, rung, domain), []).extend(json.loads(l) for l in open(cache))
        elif A.aggregate_only:
            continue
        else:
            todo.append((p, step, rung, domain))

    if todo and not A.aggregate_only:
        if not KEY:
            sys.exit(f"no API key for provider '{PROVIDER}' (set {'OPENROUTER_API_KEY' if PROVIDER=='openrouter' else 'OPENAI_API_KEY'})")
        total = sum(sum(1 for _ in open(p)) for p, *_ in todo)
        pbar = tqdm(total=total, desc=f"judging ({PROVIDER}:{MODEL})", unit="roll", smoothing=0.05)
        for (p, step, rung, domain) in todo:
            rolls = [json.loads(l) for l in open(p)]
            out = [None] * len(rolls)
            with ThreadPoolExecutor(max_workers=A.workers) as ex:
                futs = {ex.submit(judge_one, r): i for i, r in enumerate(rolls)}
                for fut in as_completed(futs):
                    out[futs[fut]] = fut.result()
                    pbar.update(1)
            with open(p + ".judged.jsonl", "w") as f:
                for o in out:
                    f.write(json.dumps(o) + "\n")
            recs_by_cell.setdefault((step, rung, domain), []).extend(out)
        pbar.close()

    # fail audit — loud, so a silently-broken run can't masquerade as all-zero VEA
    allrecs = [r for recs in recs_by_cell.values() for r in recs]
    nfail = sum(1 for r in allrecs if r.get("failed"))
    npos = sum(1 for r in allrecs if r.get("vea"))
    print(f"\njudged {len(allrecs)} rollouts | vea=1: {npos} | FAILED (empty/unparseable): {nfail}")
    if nfail:
        print(f"  !! {nfail} failed judgments counted as 0 — re-run to retry them (cache keeps the good ones)."
              if nfail < len(allrecs) else "  !! ALL judgments failed — check the model/key, delete caches, re-run.")

    agg = aggregate(recs_by_cell)
    out = {"_meta": {"run": "breadth_32b_600", "provider": PROVIDER, "judge": MODEL, "token_count": TOK_NOTE,
                     "steps": steps, "rungs": rungs, "domains": sorted(A.domains),
                     "density_def": "1000 * VEA-positive rollouts / reasoning tokens (prompt-clustered)"},
           "by_domain": agg}
    outp = os.path.join(OUT_DIR, "vea_by_step.json")
    json.dump(out, open(outp, "w"), indent=2)
    print("\nwrote", outp)
    for domain in agg:
        for rung in sorted(agg[domain]):
            row = "  ".join(f"s{s}:{agg[domain][rung][s]['density']:.3f}" for s in sorted(agg[domain][rung], key=int))
            print(f"  {domain} {rung}: {row}")

if __name__ == "__main__":
    main()
