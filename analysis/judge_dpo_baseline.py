"""Judge the DPO (pre-RL) baseline's IF rollouts -> the single DPO_DENSITY reference line.

The breadth grid's reference line is the pre-RL checkpoint (Olmo-3-32B-Think-DPO), evaluated
through the SAME IF probe. Its rollouts live flat (no step_ dir, model label 'pretrained'):
    runs/baseline_32b_preRL/rollouts/pretrained__if_k{1..5}.jsonl
We judge them with the SAME Nemotron judge + SAME CoT extraction + SAME prompt-clustered density
as judge_density.py (imported), so the baseline is apples-to-apples with the RL points.

Output: one density (+SE) aggregated over all 5 IF-buckets -> runs/baseline_32b_preRL/analysis/dpo_density.json
and prints the DPO_DENSITY value to pass to plot_vea_vs_step.py as the dashed reference line.

  OPENROUTER_API_KEY=... python analysis/judge_dpo_baseline.py            # ~2000 rollouts, ~10-15 min @15 workers
  python analysis/judge_dpo_baseline.py --aggregate-only                  # rebuild from cache, no API
"""
import os, sys, json, glob, argparse, statistics as st, collections
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

SD = os.path.dirname(os.path.abspath(__file__))
_REAL_ARGV = sys.argv[:]                          # keep THIS script's real args
sys.argv = ["judge_density", "--domains", "if"]   # satisfy judge_density's module-level argparse on import
sys.path.insert(0, SD)
import judge_density as JD   # reuse call / judge_one / reasoning_of / ntok / MODEL / PROVIDER / KEY
sys.argv = _REAL_ARGV                             # restore so OUR argparse (below) parses correctly

RUN_DIR = os.path.join(os.path.dirname(SD), "runs", "baseline_32b_preRL")
ROLL = os.path.join(RUN_DIR, "rollouts")
OUT_DIR = os.path.join(RUN_DIR, "analysis"); os.makedirs(OUT_DIR, exist_ok=True)

ap = argparse.ArgumentParser()
ap.add_argument("--workers", type=int, default=15)
ap.add_argument("--aggregate-only", action="store_true")
A = ap.parse_args()

def main():
    files = sorted(glob.glob(os.path.join(ROLL, "*__if_k*.jsonl")))
    files = [f for f in files if not f.endswith(".judged.jsonl")]
    if not files:
        sys.exit(f"no DPO IF rollouts under {ROLL}/*__if_k*.jsonl")
    print(f"provider={JD.PROVIDER}  model={JD.MODEL}  DPO IF files={len(files)}")

    recs = []
    todo = []
    for p in files:
        cache = p + ".judged.jsonl"
        if os.path.exists(cache) and os.path.getsize(cache) > 0:
            recs.extend(json.loads(l) for l in open(cache))
        elif not A.aggregate_only:
            todo.append(p)

    if todo:
        if not JD.KEY:
            sys.exit(f"no API key for provider '{JD.PROVIDER}'")
        total = sum(sum(1 for _ in open(p)) for p in todo)
        pbar = tqdm(total=total, desc=f"judging DPO baseline ({JD.PROVIDER}:{JD.MODEL})", unit="roll", smoothing=0.05)
        for p in todo:
            rolls = [json.loads(l) for l in open(p)]
            out = [None] * len(rolls)
            with ThreadPoolExecutor(max_workers=A.workers) as ex:
                futs = {ex.submit(JD.judge_one, r): i for i, r in enumerate(rolls)}
                for fut in as_completed(futs):
                    out[futs[fut]] = fut.result(); pbar.update(1)
            with open(p + ".judged.jsonl", "w") as f:
                for o in out:
                    f.write(json.dumps(o) + "\n")
            recs.extend(out)
        pbar.close()

    nfail = sum(1 for r in recs if r.get("failed"))
    npos = sum(1 for r in recs if r.get("vea"))
    print(f"\njudged {len(recs)} DPO rollouts | vea=1: {npos} | FAILED: {nfail}")
    if nfail:
        print(f"  !! {nfail} failed (counted as 0) — re-run to retry them.")

    # prompt-clustered density over ALL if-buckets -> one baseline value
    pden = collections.defaultdict(lambda: [0, 0])
    per = collections.defaultdict(lambda: [0, 0])
    for r in recs:
        pid = r["prompt_id"]
        pden[pid][0] += int(bool(r["vea"])); pden[pid][1] += int(r["rtok"])
        per[pid][0] += int(bool(r["vea"])); per[pid][1] += 1
    pd = [1000 * v / t for v, t in pden.values() if t]
    dmu = st.mean(pd) if pd else 0.0
    dse = st.pstdev(pd) / len(pd) ** 0.5 if len(pd) > 1 else 0.0
    rates = [v / n for v, n in per.values() if n]
    vea_pct = 100 * st.mean(rates) if rates else 0.0

    out = {"run": "baseline_32b_preRL", "model": "allenai/Olmo-3-32B-Think-DPO",
           "judge": JD.MODEL, "token_count": JD.TOK_NOTE,
           "density": round(dmu, 4), "density_se": round(dse, 4),
           "vea_pct": round(vea_pct, 2), "n_rollouts": len(recs), "n_prompts": len(per),
           "vea_pos": npos, "r_tokens": sum(int(r["rtok"]) for r in recs)}
    outp = os.path.join(OUT_DIR, "dpo_density.json")
    json.dump(out, open(outp, "w"), indent=2)
    print("\nwrote", outp)
    print(f"  DPO density = {dmu:.4f} ± {dse:.4f} per 1k reasoning tokens   (vea {vea_pct:.1f}%)")
    print(f"\n  -> plot the reference line with:")
    print(f"     DPO_DENSITY={dmu:.4f} python analysis/plot_vea_vs_step.py --domains if")

if __name__ == "__main__":
    main()
