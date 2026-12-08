"""threshold_sensitivity.py -- Robustness of the two-of-four (G_X >= 2) responsiveness rule to
alternative thresholds AND to a continuous (threshold-free) response representation.

Motivation (reviewer response)
-------------------------------
The intervention-response taxonomy (taxonomy_nested_information.py) assigns each baseline failure a
phenotype by comparing per-split integer count-gains G_X = C_X - C_control against a fixed
THRESHOLD_COUNT = 2 (out of 4 solver draws / labeling split). That cut was chosen during analysis
development with cross-split agreement in view. A reviewer asks the obvious question: do the
conclusions survive (a) another reasonable threshold, and (b) a continuous response representation
that never discretizes to a count at all?

This script answers both, for the PUBLISHED Qwen taxonomy and the Llama replication.

Data provenance (important, honest note)
----------------------------------------
The published cross-fit taxonomy is the SINGLE-BRIEF fixed-scaffold reproducibility analysis: one
fixed brief per condition, 8 solver draws split into Split A (draws 0-3) vs Split B (draws 4-7).
The raw single-brief Qwen draw-level file (the old `repeat`-keyed solve_results.jsonl) has since
been overwritten by the newer 4-brief-instance design (brief_instance x solver_draw), which is a
DIFFERENT experiment (brief-regeneration robustness, Fig. 3) and must NOT be run through the
single-brief A/B split. We therefore source the per-split gains for BOTH models from the surviving,
published pipeline output `taxonomy_nested_results.csv` (columns G_S_A/G_C_A/G_R_A and
G_S_B/G_C_B/G_R_B are the integer count-gains per labeling split). This is exactly the surviving
aggregate the earlier threshold_robustness.csv was computed from, and it reproduces the published
split structure and numbers by construction. For Llama the raw draw-level file still carries these
splits, and the CSV is its faithful summary.

Resolution note for the "continuous" analysis: with 4 draws per labeling split, a per-split
response RATE lives on the 5-point grid {0, .25, .50, .75, 1.0}; there is no finer hidden signal to
recover. "Continuous representation" here means using that rate (= count / 4) directly, with no
binary cut -- and sweeping the margin continuously. The substantive finding is that the gain
distribution is bimodal on this grid, so the phenotype assignment is not an artifact of where the
cut is drawn.

What "surviving" means (the headline conclusions):
  * persistent dominates (~72% of failures);
  * the responsive phenotypes (information-responsive, choice-conditioned responsive) stay real and
    separable;
  * cross-fit reproducibility stays high for Qwen (noisier but same ordering for Llama).

Design notes
------------
* The classification tree is IDENTICAL to the taxonomy's classify() -- only the threshold is a
  parameter here. In count space the cut is an integer tau in {1,2,3}; in rate space it is a
  continuous margin tau in {0.25, 0.34, 0.50, 0.75} (0.34 = the original pre-registered rate margin;
  0.50 == G>=2/4, the published rule; the five-way framework's thr=0.5 is exactly this).
* Cross-fitting mirrors the taxonomy: classify on Split A, also on Split B; agreement / Cohen's
  kappa are computed on the true n (questions), NOT doubled.

Outputs (per model, into that model's interventions dir):
    threshold_sensitivity_{model}.csv   -- one row per threshold setting: per-category counts,
                                           persistent count/%, cross-fit agreement %, Cohen's kappa
    threshold_sensitivity_{model}.json  -- bimodality band fractions, Spearman rhos, reclassification
                                           -stability curve, and the sweep table (for the figure)

Usage
-----
    python threshold_sensitivity.py --model qwen
    python threshold_sensitivity.py --model llama
    python threshold_sensitivity.py                 # both
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent

# Qwen and Llama differ only by the interventions dir that holds taxonomy_nested_results.csv.
MODELS = {
    "qwen": HERE / "interventions",
    "llama": HERE / "interventions_llama_fixed",
}

DRAWS_PER_SPLIT = 4                               # 4 solver draws per labeling split
COUNT_THRESHOLDS = [1, 2, 3]                      # integer counts out of 4 (discrete sweep)
RATE_THRESHOLDS = [0.25, 0.34, 0.50, 0.75]        # continuous rate margins (threshold-free sweep)
PUBLISHED_RATE = 0.50                             # == G >= 2/4, the published rule

# Reporting-only headline collapse, identical to the taxonomy's HEADLINE_CORE / to_headline().
HEADLINE_CORE = {"information-responsive", "choice-conditioned responsive", "persistent"}
CATEGORIES = ["information-responsive", "choice-conditioned responsive",
              "discordant information response", "reasoning-responsive", "persistent"]
# The three "fine-grained informational routes" the reviewer contrasts against coarse persistent
# non-response; pooled they form the informational super-category.
FINE_ROUTES = {"information-responsive", "choice-conditioned responsive",
               "discordant information response"}


# --------------------------------------------------------------------------- data
def load_split_gains(model: str):
    """Return (failures, count_sg, rate_sg) from the surviving taxonomy_nested_results.csv.

    count_sg[q] = (gains_A, gains_B) with integer count-gains; rate_sg[q] = same / DRAWS_PER_SPLIT.
    Only baseline-FAILURE questions (baseline_stable_correct != True) enter, matching the taxonomy.
    """
    df = pd.read_csv(MODELS[model] / "taxonomy_nested_results.csv")
    df = df[df["baseline_stable_correct"] != True].copy()  # noqa: E712
    df["question_no"] = df["question_no"].astype(str)
    count_sg, rate_sg = {}, {}
    for _, r in df.iterrows():
        q = r["question_no"]
        ga = dict(G_S=r["G_S_A"], G_C=r["G_C_A"], G_R=r["G_R_A"])
        gb = dict(G_S=r["G_S_B"], G_C=r["G_C_B"], G_R=r["G_R_B"])
        count_sg[q] = (ga, gb)
        rate_sg[q] = ({k: v / DRAWS_PER_SPLIT for k, v in ga.items()},
                      {k: v / DRAWS_PER_SPLIT for k, v in gb.items()})
    return list(count_sg.keys()), count_sg, rate_sg


# --------------------------------------------------------------------------- classify (parametrized)
def classify(gains: dict, thr: float) -> str:
    """The taxonomy's decision tree with the threshold made a parameter. Works for integer
    count-gains (thr in {1,2,3}) and continuous rate-gains (thr in (0,1))."""
    g_s, g_c, g_r = gains["G_S"], gains["G_C"], gains["G_R"]
    if any(pd.isna(v) for v in (g_s, g_c, g_r)):
        return "insufficient_data"
    s_hit, c_hit, r_hit = g_s >= thr, g_c >= thr, g_r >= thr
    if s_hit and c_hit:
        return "information-responsive"
    if (not s_hit) and c_hit:
        return "choice-conditioned responsive"
    if s_hit and (not c_hit):
        return "discordant information response"
    return "reasoning-responsive" if r_hit else "persistent"


def to_headline(label: str) -> str:
    if label == "insufficient_data":
        return "insufficient_data"
    return label if label in HEADLINE_CORE else "discordant/other"


def cohen_kappa(y_a, y_b) -> float:
    labels = sorted(set(y_a) | set(y_b))
    idx = {l: i for i, l in enumerate(labels)}
    n = len(y_a)
    if n == 0:
        return float("nan")
    obs = np.zeros((len(labels), len(labels)))
    for a, b in zip(y_a, y_b):
        obs[idx[a], idx[b]] += 1
    po = np.trace(obs) / n
    ra, cb = obs.sum(axis=1) / n, obs.sum(axis=0) / n
    pe = float(np.sum(ra * cb))
    return (po - pe) / (1 - pe) if (1 - pe) > 1e-12 else float("nan")


# --------------------------------------------------------------------------- sweeps + evidence
def sweep_row(setting: str, thr: float, split_gains: dict) -> dict:
    """Classify every failure on Split A and Split B at threshold `thr`; return counts + agreement."""
    lab_A = {q: classify(ga, thr) for q, (ga, gb) in split_gains.items()}
    lab_B = {q: classify(gb, thr) for q, (ga, gb) in split_gains.items()}
    real = [q for q in split_gains
            if lab_A[q] != "insufficient_data" and lab_B[q] != "insufficient_data"]
    counts = {c: sum(lab_A[q] == c for q in split_gains if lab_A[q] != "insufficient_data")
              for c in CATEGORIES}
    n_real_A = sum(v != "insufficient_data" for v in lab_A.values())
    agree = sum(lab_A[q] == lab_B[q] for q in real)
    persistent = counts["persistent"]
    row = dict(setting=setting, threshold=thr, n_classified_A=n_real_A)
    row.update({c: counts[c] for c in CATEGORIES})
    row.update(dict(
        persistent_pct=round(100 * persistent / n_real_A, 1) if n_real_A else float("nan"),
        n_agreement=len(real),
        AB_agreement=agree,
        AB_agreement_pct=round(100 * agree / len(real), 1) if real else float("nan"),
        cohen_kappa=round(cohen_kappa([lab_A[q] for q in real], [lab_B[q] for q in real]), 3)
        if real else float("nan"),
    ))
    return row


def reclassification_stability(rate_sg: dict, grid: np.ndarray) -> list[dict]:
    """Sweep the continuous threshold finely; count how many failures change HEADLINE label relative
    to the published tau=0.50. A flat plateau near 0.50 == robustness (few boundary reclassifications)."""
    def headline_at(thr):
        return {q: to_headline(classify(ga, thr))
                for q, (ga, gb) in rate_sg.items()
                if classify(ga, thr) != "insufficient_data"}
    ref = headline_at(PUBLISHED_RATE)
    curve = []
    for thr in grid:
        h = headline_at(float(thr))
        common = set(h) & set(ref)
        changed = sum(h[q] != ref[q] for q in common)
        curve.append(dict(threshold=round(float(thr), 4), n=len(common), changed=int(changed),
                          persistent=sum(v == "persistent" for v in h.values()),
                          changed_pct=round(100 * changed / len(common), 2) if common else float("nan")))
    return curve


def bimodality_bands(rate_sg: dict) -> dict:
    """Pool the continuous stem/choice/reasoning gains across both splits; report the fraction of
    |gain| that is decisive (near 0 or >= .50) vs. sitting in the ambiguous [.25,.50) band."""
    out = {}
    for axis, key in [("stem", "G_S"), ("choice", "G_C"), ("reasoning", "G_R")]:
        vals = [abs(g[key]) for _, (ga, gb) in rate_sg.items() for g in (ga, gb)
                if not pd.isna(g[key])]
        v = np.array(vals)
        out[axis] = dict(
            n=len(v),
            frac_near_zero=round(float(np.mean(v < 0.25)), 3),                 # decisively no gain
            frac_boundary=round(float(np.mean((v >= 0.25) & (v < 0.50))), 3),  # ambiguous band
            frac_strong=round(float(np.mean(v >= 0.50)), 3),                   # decisively responsive
        )
    return out


def spearman(x, y) -> float:
    """Spearman rank correlation (threshold-free reproducibility of the continuous signal)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = ~(np.isnan(x) | np.isnan(y))
    x, y = x[m], y[m]
    if len(x) < 3:
        return float("nan")
    rx = pd.Series(x).rank().to_numpy()
    ry = pd.Series(y).rank().to_numpy()
    rx, ry = rx - rx.mean(), ry - ry.mean()
    denom = np.sqrt((rx**2).sum() * (ry**2).sum())
    return float((rx * ry).sum() / denom) if denom > 1e-12 else float("nan")


def per_category_agreement(split_gains: dict, thr: float) -> dict:
    """Per-category exact cross-fit reproducibility: for each Split-A category c, the fraction of
    those questions that receive the SAME label on Split B (row-normalized confusion diagonal).
    Also a fine-vs-coarse contrast: persistent vs pooled informational routes, plus the coarse
    "stays informational" rate (fine-route questions that land in ANY informational route on B).

    This is the reviewer's key ordering test -- do fine-grained routes reproduce less well than
    coarse persistent non-response?
    """
    lab_A = {q: classify(ga, thr) for q, (ga, gb) in split_gains.items()}
    lab_B = {q: classify(gb, thr) for q, (ga, gb) in split_gains.items()}
    qs = [q for q in split_gains
          if lab_A[q] != "insufficient_data" and lab_B[q] != "insufficient_data"]

    per_cat = {}
    for c in CATEGORIES:
        sel = [q for q in qs if lab_A[q] == c]
        same = sum(lab_B[q] == c for q in sel)
        per_cat[c] = dict(n_A=len(sel), n_same=same,
                          pct=round(100 * same / len(sel), 1) if sel else float("nan"))

    pers = [q for q in qs if lab_A[q] == "persistent"]
    fine = [q for q in qs if lab_A[q] in FINE_ROUTES]
    pers_exact = sum(lab_B[q] == "persistent" for q in pers)
    fine_exact = sum(lab_B[q] == lab_A[q] for q in fine)          # same fine route on B
    fine_coarse = sum(lab_B[q] in FINE_ROUTES for q in fine)      # any informational route on B
    contrast = dict(
        persistent_n=len(pers), persistent_exact_pct=round(100 * pers_exact / len(pers), 1) if pers else float("nan"),
        fine_n=len(fine), fine_exact_pct=round(100 * fine_exact / len(fine), 1) if fine else float("nan"),
        fine_stays_informational_pct=round(100 * fine_coarse / len(fine), 1) if fine else float("nan"),
    )
    return dict(threshold=thr, per_category=per_cat, contrast=contrast)


# --------------------------------------------------------------------------- per-model driver
def analyze_model(model: str) -> dict:
    out_dir = MODELS[model]
    failures, count_sg, rate_sg = load_split_gains(model)

    print(f"\n{'='*78}\nMODEL: {model.upper()}   ({out_dir.name})\n{'='*78}")
    print(f"baseline-failure questions entering taxonomy: {len(failures)}")

    rows = []
    for thr in COUNT_THRESHOLDS:
        rows.append(sweep_row(f"count G>={thr}", thr, count_sg))
    for thr in RATE_THRESHOLDS:
        tag = "  (published == G>=2/4)" if abs(thr - PUBLISHED_RATE) < 1e-9 else ""
        rows.append(sweep_row(f"rate delta>={thr:g}{tag}", thr, rate_sg))
    sweep = pd.DataFrame(rows)
    sweep.to_csv(out_dir / f"threshold_sensitivity_{model}.csv", index=False)

    print("\n--- Threshold sweep (label_from_A counts; persistent %; cross-fit agreement / kappa) ---")
    show = ["setting", "persistent", "persistent_pct", "information-responsive",
            "choice-conditioned responsive", "AB_agreement_pct", "cohen_kappa"]
    print(sweep[show].to_string(index=False))
    # Note: the five-way framework (interaction_unified_*.py) uses thr=0.5 in rate space, i.e. the
    # `rate delta>=0.5` row above -- its persistent %/agreement are covered by this sweep.

    bands = bimodality_bands(rate_sg)
    print("\n--- Bimodality of continuous gains (|delta| = |count/4|, pooled over both splits) ---")
    for axis, d in bands.items():
        print(f"  {axis:9s}: near-0 (<.25) {d['frac_near_zero']:.2f} | boundary [.25,.50) "
              f"{d['frac_boundary']:.2f} | strong (>=.50) {d['frac_strong']:.2f}   (n={d['n']})")

    rho = {}
    for axis, key in [("stem", "G_S"), ("choice", "G_C"), ("reasoning", "G_R")]:
        xa = [rate_sg[q][0][key] for q in failures]
        xb = [rate_sg[q][1][key] for q in failures]
        rho[axis] = round(spearman(xa, xb), 3)
    print("\n--- Threshold-free reproducibility: Spearman rho(Split-A, Split-B) continuous gains ---")
    print(f"  stem {rho['stem']} | choice {rho['choice']} | reasoning {rho['reasoning']}")

    grid = np.round(np.arange(0.05, 1.0001, 0.05), 4)
    curve = reclassification_stability(rate_sg, grid)
    near = [c for c in curve if abs(c["threshold"] - PUBLISHED_RATE) < 0.11]
    print("\n--- Reclassification stability vs published tau=0.50 (headline label) ---")
    print("  " + " | ".join(f"tau={c['threshold']:.2f}: {c['changed_pct']:.0f}% changed" for c in near))

    # Per-category exact cross-fit reproducibility across the integer thresholds (reviewer's key
    # ordering test: fine-grained routes vs coarse persistent non-response).
    per_cat = [per_category_agreement(count_sg, thr) for thr in COUNT_THRESHOLDS]
    pc_rows = []
    for pc in per_cat:
        for c in CATEGORIES:
            d = pc["per_category"][c]
            pc_rows.append(dict(threshold=f"G>={pc['threshold']}", category=c,
                                n_A=d["n_A"], n_same=d["n_same"], pct=d["pct"]))
    pd.DataFrame(pc_rows).to_csv(out_dir / f"threshold_percategory_{model}.csv", index=False)

    print("\n--- Per-category exact cross-fit reproducibility  P(B==A | A==c)  by threshold ---")
    hdr = "  category                          " + "  ".join(f"G>={t}" for t in COUNT_THRESHOLDS)
    print(hdr)
    for c in CATEGORIES:
        cells = "  ".join(f"{pc['per_category'][c]['pct']:>4}% ({pc['per_category'][c]['n_A']:>3})"
                          for pc in per_cat)
        print(f"  {c:32s}{cells}")
    print("  " + "-" * 60)
    print("  fine-vs-coarse contrast (exact reproducibility):")
    for pc in per_cat:
        k = pc["contrast"]
        print(f"    G>={pc['threshold']}: persistent {k['persistent_exact_pct']}% (n={k['persistent_n']})"
              f"  vs  fine-route {k['fine_exact_pct']}% (n={k['fine_n']})"
              f"  [fine stays informational {k['fine_stays_informational_pct']}%]")

    result = dict(model=model, n_failures=len(failures),
                  sweep=sweep.to_dict(orient="records"),
                  bimodality=bands, spearman=rho, stability_curve=curve,
                  per_category=per_cat)
    (out_dir / f"threshold_sensitivity_{model}.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8")
    print(f"\n-> {out_dir / f'threshold_sensitivity_{model}.csv'}")
    print(f"-> {out_dir / f'threshold_sensitivity_{model}.json'}")
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["qwen", "llama"], default=None,
                    help="which model (default: both)")
    args = ap.parse_args()
    for m in ([args.model] if args.model else ["qwen", "llama"]):
        analyze_model(m)


if __name__ == "__main__":
    main()
