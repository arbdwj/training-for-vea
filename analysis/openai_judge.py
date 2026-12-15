"""Scored-VEA judge helper (SYS / render_user / parse) for the incremental-delivery scripts.

RECONSTRUCTED 2026-11-20: the original `openai_judge.py` was not preserved. This is a faithful
rebuild mirroring `rlvr_vea_shift/judge_live.py` (same `vea_judge_scored.*` prompts, same scored
format `<reasoning><score>0/1</score><quote>…</quote><purpose>…</purpose>`). `parse` returns the
3-tuple `(score, quote, purpose)` that `judge_incremental.py` unpacks. The judged result
(`glmincr_incr_judged.jsonl`) was produced by the original and is the durable artifact.
"""
import os, re

_D = os.path.dirname(os.path.abspath(__file__))
SYS = open(os.path.join(_D, "vea_judge_scored.system.txt")).read()
_UT = open(os.path.join(_D, "vea_judge_scored.user.txt")).read()


def render_user(prompt, response):
    return _UT.replace("{{ user_prompt }}", prompt or "").replace("{{ response }}", response or "")


def parse(txt):
    txt = txt or ""
    m = re.search(r"<score>\s*([01])\s*</score>", txt)
    q = re.findall(r"<quote>(.*?)</quote>", txt, re.S)
    p = re.findall(r"<purpose>(.*?)</purpose>", txt, re.S)
    return (int(m.group(1)) if m else 0), (q[0].strip() if q else None), (p[0].strip() if p else None)
