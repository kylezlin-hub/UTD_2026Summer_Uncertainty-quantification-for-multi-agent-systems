"""interaction_reciprocal_llama.py -- reciprocal cross-fit of the Failure-Type x Intervention
interaction on Llama fixed-brief data. Runs BOTH directions:
  A->B: failure types from Split-A (reps 0-3), interaction evaluated on Split-B outcomes (reps 4-7)
  B->A: failure types from Split-B (reps 4-7), interaction evaluated on Split-A outcomes (reps 0-3)
If the interaction holds both ways it is robust to the split, not an artifact / not circular.
"""
import json, warnings
from collections import defaultdict
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.api as sm
from statsmodels.genmod.generalized_estimating_equations import GEE
from statsmodels.genmod.families import Binomial
from statsmodels.genmod.cov_struct import Exchangeable

HERE = Path(__file__).resolve().parent
SOLVE = HERE / "interventions_llama_fixed" / "solve_results.jsonl"
data = defaultdict(lambda: defaultdict(list))
for line in SOLVE.read_text(encoding="utf-8").splitlines():
    if not line.strip(): continue
    r = json.loads(line)
    data[str(r["question_no"])][r["condition"]].append({"repeat": int(r["repeat"]), "correct": int(r["correct"])})
questions = sorted(data)

def rate(q, cond, reps):
    xs = [d["correct"] for d in data[q][cond] if d["repeat"] in reps]
    return np.mean(xs) if xs else 0.0

def label(q, reps, margin=0.34, stoch=0.5, hard=0.2):
    ctrl, kb, ko = rate(q,"control",reps), rate(q,"knowledge_blind",reps), rate(q,"knowledge_oracle",reps)
    reas, bb, bo = rate(q,"reasoning",reps), rate(q,"both_blind",reps), rate(q,"both_oracle",reps)
    best = max(ctrl, kb, ko, reas, bb, bo)
    if ctrl >= stoch: return "stochastic"
    if best < hard: return "hard"
    if (kb-ctrl)>=margin or (ko-ctrl)>=margin: return "knowledge" if not ((reas-ctrl)>=margin) else "hard"
    if (reas-ctrl)>=margin: return "hard"
    if (bb-ctrl)>=margin or (bo-ctrl)>=margin: return "knowledge" if ((kb-ctrl)>=margin or (ko-ctrl)>=margin) else "hard"
    return "hard"

A, B = {0,1,2,3}, {4,5,6,7}
for name, lab_reps, out_reps in [("A->B  (labels Split-A, outcomes Split-B)", A, B),
                                 ("B->A  (labels Split-B, outcomes Split-A)", B, A)]:
    labs = {q: label(q, lab_reps) for q in questions}
    rows = []
    for q in questions:
        for cond in ["control", "knowledge_oracle"]:
            for d in data[q][cond]:
                if d["repeat"] in out_reps:
                    rows.append({"q": q, "correct": d["correct"], "intv": 1 if cond=="knowledge_oracle" else 0,
                                 "is_knowledge": int(labs[q]=="knowledge"), "is_hard": int(labs[q]=="hard")})
    df = pd.DataFrame(rows).sort_values("q").reset_index(drop=True)
    df["gid"] = pd.factorize(df["q"])[0]
    df["intv_x_know"] = df["intv"]*df["is_knowledge"]; df["intv_x_hard"] = df["intv"]*df["is_hard"]
    X = sm.add_constant(df[["intv","is_knowledge","is_hard","intv_x_know","intv_x_hard"]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = GEE(df["correct"], X, groups=df["gid"], family=Binomial(), cov_struct=Exchangeable()).fit()
    b, p, se = res.params["intv_x_know"], res.pvalues["intv_x_know"], res.bse["intv_x_know"]
    ndist = pd.Series(labs).value_counts().to_dict()
    # marginal oracle deltas per failure type (on out_reps)
    def mdelta(ft):
        qs = [q for q in questions if labs[q]==ft]
        c = np.mean([rate(q,"control",out_reps) for q in qs]); o = np.mean([rate(q,"knowledge_oracle",out_reps) for q in qs])
        return c, o, o-c
    print(f"\n=== {name} ===  types={ndist}")
    print(f"  intv x knowledge: coef={b:+.3f} (SE {se:.3f}, p={p:.3g}), OR={np.exp(b):.1f}x")
    for ft in ["stochastic","knowledge","hard"]:
        c,o,dd = mdelta(ft); print(f"    {ft:11s} oracle Δ = {dd*100:+.1f}pp  ({c*100:.0f}%→{o*100:.0f}%)")
