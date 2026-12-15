"""Judge VEA + density for the (rung × step) grid -> data for the VEA-density-vs-step figure.

Reads   runs/<run>/rollouts/step_<S>/<rung>__<domain>_k<kk>.jsonl
        (record schema: prompt_id, k, completion, model, domain)
judges  each rollout's CoT for VEA with gpt-5-mini (scored rubric: <score>1</score>),
counts  reasoning tokens, and aggregates per (rung, step, domain):
          density  = 1000 * (#VEA-positive rollouts) / (sum reasoning tokens)   [per 1k tokens]
          vea_rate = mean per-rollout VEA (%)
          CI       = prompt-clustered (per-prompt rate -> mean/SE over prompts)
writes  runs/<run>/analysis/vea_by_step.json   (+ per-cell *.judged.jsonl cache)

  OPENAI_API_KEY=... python analysis/judge_density.py                       # ID panel (domain=if)
  OPENAI_API_KEY=... python analysis/judge_density.py --domains if code general math mix
  python analysis/judge_density.py --aggregate-only                         # re-aggregate the cache

The judgment cache means a re-run (e.g. to add OOD domains or re-aggregate) is nearly free —
already-judged rollouts are skipped.
"""
import os, sys, re, json, glob, argparse, statistics as st, collections
from concurrent.futures import ThreadPoolExecutor
import urllib.request

SD = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SD)
import openai_judge as J   # SYS / render_user(prompt, response) / parse(txt)->(score,quote,purpose)

RUN_DIR = os.path.join(os.path.dirname(SD), "runs", "breadth_32b_600")
ROLL = os.path.join(RUN_DIR, "rollouts")
OUT_DIR = os.path.join(RUN_DIR, "analysis"); os.makedirs(OUT_DIR, exist_ok=True)
KEY = os.environ.get("OPENAI_API_KEY", "")
MODEL = os.environ.get("VEA_JUDGE_MODEL", "gpt-5-mini")

ap = argparse.ArgumentParser()
ap.add_argument("--domains", nargs="+", default=["if"], help="which eval domains to judge (default: if = the Precise-IF ID panel)")
ap.add_argument("--workers", type=int, default=24)
ap.add_argument("--aggregate-only", action="store_true", help="skip judging; rebuild vea_by_step.json from cached *.judged.jsonl")
A = ap.parse_args()

# ---- reasoning extraction + token count -------------------------------------------------
_THINK = re.compile(r"<think>(.*?)</think>", re.S)
def reasoning_of(completion: str) -> str:
    m = _THINK.search(completion or "")
    return (m.group(1) if m else (completion or "")).strip()

try:
    import tiktoken; _ENC = tiktoken.get_encoding("cl100k_base")
    def ntok(s): return len(_ENC.encode(s or ""))
    TOK_NOTE = "tiktoken/cl100k_base (approx; consistent across cells)"
except Exception:
    def ntok(s): return int(len(re.findall(r"\S+", s or "")) / 0.75)  # ~words*1.33
    TOK_NOTE = "word-count*1.33 approximation (tiktoken unavailable)"

# ---- judge one rollout ------------------------------------------------------------------
def call(messages):
    body = json.dumps({"model": MODEL, "messages": messages, "max_completion_tokens": 2000}).encode()
    for _ in range(4):
        try:
            req = urllib.request.Request("https://api.openai.com/v1/chat/completions", data=body,
                headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"})
            c = json.load(urllib.request.urlopen(req, timeout=240))["choices"][0]["message"]["content"]
            if c and c.strip(): return c
        except Exception: pass
    return ""

def judge_file(path):
    """Judge every rollout in one cell file; cache to <path>.judged.jsonl; return list of records."""
    cache = path + ".judged.jsonl"
    if os.path.exists(cache) and os.path.getsize(cache) > 0:
        return [json.loads(l) for l in open(cache)]
    rolls = [json.loads(l) for l in open(path)]
    def one(r):
        cot = reasoning_of(r.get("completion", ""))
        txt = call([{"role": "system", "content": J.SYS},
                    {"role": "user", "content": J.render_user("(precise-IF eval prompt)", cot)}])
        score, quote, _ = J.parse(txt)
        return {"prompt_id": r.get("prompt_id"), "k": r.get("k"), "domain": r.get("domain"),
                "vea": int(score), "rtok": ntok(cot), "quote": quote}
    with ThreadPoolExecutor(max_workers=A.workers) as ex:
        out = list(ex.map(one, rolls))
    with open(cache, "w") as f:
        for o in out: f.write(json.dumps(o) + "\n")
    return out

# ---- walk the grid ----------------------------------------------------------------------
# rollouts/step_<S>/<rung>__<domain>_k<kk>.jsonl  ; rung label like "k1","k3","k5"
CELL = re.compile(r".*/step_(\d+)/(k\d+)__([a-z]+)_k(\d+)\.jsonl$")

def discover():
    cells = []
    for p in sorted(glob.glob(os.path.join(ROLL, "step_*", "*.jsonl"))):
        if p.endswith(".judged.jsonl"): continue
        m = CELL.match(p)
        if not m: continue
        step, rung, domain, bucket = int(m.group(1)), m.group(2), m.group(3), int(m.group(4))
        if domain in A.domains:
            cells.append((p, step, rung, domain, bucket))
    return cells

def aggregate(records_by_cell):
    """records_by_cell: {(step,rung,domain): [judged recs]} -> nested aggregate dict."""
    agg = collections.defaultdict(lambda: collections.defaultdict(dict))  # domain->rung->step->stats
    bykey = collections.defaultdict(list)
    for (step, rung, domain), recs in records_by_cell.items():
        bykey[(domain, rung, step)].extend(recs)
    for (domain, rung, step), recs in bykey.items():
        vpos = sum(int(bool(r["vea"])) for r in recs)
        rtok = sum(int(r["rtok"]) for r in recs) or 1
        # prompt-clustered rate + SE
        per = collections.defaultdict(lambda: [0, 0])
        for r in recs:
            per[r["prompt_id"]][0] += int(bool(r["vea"])); per[r["prompt_id"]][1] += 1
        rates = [v / n for v, n in per.values() if n]
        mu = 100 * st.mean(rates) if rates else 0.0
        se = 100 * st.pstdev(rates) / len(rates) ** 0.5 if len(rates) > 1 else 0.0
        # density + its SE (per-prompt density, clustered)
        pd = []
        pden = collections.defaultdict(lambda: [0, 0])
        for r in recs:
            pden[r["prompt_id"]][0] += int(bool(r["vea"])); pden[r["prompt_id"]][1] += int(r["rtok"])
        for v, t in pden.values():
            if t: pd.append(1000 * v / t)
        dmu = st.mean(pd) if pd else 0.0
        dse = st.pstdev(pd) / len(pd) ** 0.5 if len(pd) > 1 else 0.0
        agg[domain][rung][str(step)] = {
            "density": round(dmu, 4), "density_se": round(dse, 4),
            "vea_pct": round(mu, 2), "vea_se": round(se, 2),
            "n_rollouts": len(recs), "n_prompts": len(per), "vea_pos": vpos, "r_tokens": rtok}
    return agg

def main():
    cells = discover()
    if not cells:
        print(f"no rollout cells found under {ROLL}/step_*/ for domains {A.domains}")
        print("  (pull them from the node first: analysis/pull_rollouts.sh <host>)")
        return
    steps = sorted({c[1] for c in cells}); rungs = sorted({c[2] for c in cells})
    print(f"found {len(cells)} cells  steps={steps}  rungs={rungs}  domains={sorted({c[3] for c in cells})}")
    recs_by_cell = {}
    for i, (p, step, rung, domain, bucket) in enumerate(cells, 1):
        tag = f"step_{step}/{rung}__{domain}_k{bucket}"
        if A.aggregate_only:
            cache = p + ".judged.jsonl"
            if not os.path.exists(cache): continue
            recs = [json.loads(l) for l in open(cache)]
        else:
            if not KEY: sys.exit("OPENAI_API_KEY not set")
            print(f"[{i}/{len(cells)}] judging {tag} ...", flush=True)
            recs = judge_file(p)
        recs_by_cell.setdefault((step, rung, domain), []).extend(recs)
    agg = aggregate(recs_by_cell)
    out = {"_meta": {"run": "breadth_32b_600", "judge": MODEL, "token_count": TOK_NOTE,
                     "steps": steps, "rungs": rungs, "domains": sorted(A.domains),
                     "density_def": "1000 * VEA-positive rollouts / reasoning tokens (prompt-clustered)"},
           "by_domain": agg}
    outp = os.path.join(OUT_DIR, "vea_by_step.json")
    json.dump(out, open(outp, "w"), indent=2)
    print("wrote", outp)
    for domain in agg:
        for rung in sorted(agg[domain]):
            row = "  ".join(f"s{s}:{agg[domain][rung][s]['density']:.3f}" for s in sorted(agg[domain][rung], key=int))
            print(f"  {domain} {rung}: {row}")

if __name__ == "__main__":
    main()
