"""Deeper analysis: additional findings from the intervention data."""
import pandas as pd
import numpy as np
from scipy import stats

labels = pd.read_csv(r"C:\Proj1\Knowledge_vs_Reasoning\local\interventions\intervention_labels.csv")
features = pd.read_csv(r"C:\Proj1\Knowledge_vs_Reasoning\local\interventions\features_multiseed.csv")

LABEL_MAP = {
    "stochastic-recoverable": "stochastic",
    "knowledge-limited": "knowledge",
    "hard/unrecoverable": "hard",
    "reasoning-limited": "hard",
    "ambiguous": "hard",
    "both-sufficient": "hard",
    "interaction (both needed)": "hard",
}
labels["label_3"] = labels["label"].map(LABEL_MAP)
features["label_3"] = features["label"].map(LABEL_MAP)

print("=" * 70)
print("ADDITIONAL FINDINGS")
print("=" * 70)

# --- 1. By dataset breakdown ---
print("\n\n1. FAILURE TYPE DISTRIBUTION BY DATASET")
print("-" * 50)
ct = pd.crosstab(labels["dataset"], labels["label_3"], margins=True)
print(ct)
print("\nNormalized (row %):")
ct_norm = pd.crosstab(labels["dataset"], labels["label_3"], normalize="index") * 100
print(ct_norm.round(1))

# --- 2. Recovery by dataset ---
print("\n\n2. CONTROL RECOVERY BY DATASET x FAILURE TYPE")
print("-" * 50)
for ds in ["mmlu", "mmlu-pro", "gpqa"]:
    print(f"\n  {ds}:")
    sub = labels[labels["dataset"] == ds]
    for lbl in ["stochastic", "knowledge", "hard"]:
        ss = sub[sub["label_3"] == lbl]
        if len(ss) > 0:
            print(f"    {lbl:<14} n={len(ss):>3}  recovery={ss['control'].mean():.3f}")

# --- 3. Scaffold interference effect on stochastic ---
print("\n\n3. SCAFFOLD INTERFERENCE ON STOCHASTIC QUESTIONS")
print("-" * 50)
stoch = labels[labels["label_3"] == "stochastic"]
ctrl_rate = stoch["control"].mean()
print(f"  Control rate: {ctrl_rate:.3f}")
for s in ["knowledge_blind", "knowledge_oracle", "reasoning", "both_blind", "both_oracle"]:
    scaff_rate = stoch[s].mean()
    t_stat, p_val = stats.wilcoxon(stoch["control"].values, stoch[s].values, alternative="two-sided")
    print(f"  {s:<18}: {scaff_rate:.3f} (delta={scaff_rate-ctrl_rate:+.3f}, Wilcoxon p={p_val:.3e})")

# --- 4. Knowledge blind vs oracle gap ---
print("\n\n4. KNOWLEDGE BLIND vs ORACLE (retrieval quality gap)")
print("-" * 50)
know = labels[labels["label_3"] == "knowledge"]
blind = know["knowledge_blind"].values
oracle = know["knowledge_oracle"].values
t_stat, p_val = stats.wilcoxon(blind, oracle, alternative="less")
print(f"  Knowledge-limited questions (n={len(know)}):")
print(f"    Blind scaffold:  {blind.mean():.3f}")
print(f"    Oracle scaffold: {oracle.mean():.3f}")
print(f"    Gap:             {oracle.mean() - blind.mean():.3f}")
print(f"    Wilcoxon (blind < oracle): p={p_val:.3e}")
print(f"  Interpretation: blind retrieval recovers {blind.mean()/oracle.mean()*100:.0f}% of what oracle achieves")

# --- 5. Enrichment vs stratified questions ---
print("\n\n5. ENRICHMENT vs STRATIFIED QUESTIONS")
print("-" * 50)
labels["source"] = labels["selection_source"].fillna("correct-absent")
for src in labels["source"].unique():
    sub = labels[labels["source"] == src]
    print(f"\n  {src} (n={len(sub)}):")
    print(f"    Label dist: {sub['label_3'].value_counts().to_dict()}")
    print(f"    Control recovery: {sub['control'].mean():.3f}")
    for lbl in ["stochastic", "knowledge", "hard"]:
        ss = sub[sub["label_3"] == lbl]
        if len(ss) > 0:
            print(f"      {lbl}: {ss['control'].mean():.3f} (n={len(ss)})")

# --- 6. Confidence in labeling ---
print("\n\n6. LABEL CONFIDENCE BY TYPE")
print("-" * 50)
print(pd.crosstab(labels["label_3"], labels["confidence"]))

# --- 7. Strata patterns ---
print("\n\n7. STRATUM PATTERNS")
print("-" * 50)
print(pd.crosstab(labels["stratum"], labels["label_3"]))

# --- 8. Does reasoning scaffold EVER help? ---
print("\n\n8. REASONING SCAFFOLD ANALYSIS")
print("-" * 50)
for lbl in ["stochastic", "knowledge", "hard"]:
    sub = labels[labels["label_3"] == lbl]
    ctrl = sub["control"].values
    reas = sub["reasoning"].values
    delta = reas - ctrl
    improved = (delta > 0).sum()
    worsened = (delta < 0).sum()
    same = (delta == 0).sum()
    print(f"  {lbl:<14}: improved={improved}, worsened={worsened}, same={same}, mean_delta={delta.mean():+.3f}")

# --- 9. "Both" vs individual scaffolds ---
print("\n\n9. INTERACTION: BOTH vs INDIVIDUAL SCAFFOLDS")
print("-" * 50)
know = labels[labels["label_3"] == "knowledge"]
print("  Knowledge-limited questions:")
print(f"    knowledge_blind alone:  {know['knowledge_blind'].mean():.3f}")
print(f"    reasoning alone:        {know['reasoning'].mean():.3f}")
print(f"    both_blind:             {know['both_blind'].mean():.3f}")
print(f"    Expected if additive:   {know['knowledge_blind'].mean() + know['reasoning'].mean() - know['control'].mean():.3f}")
print(f"    both_oracle:            {know['both_oracle'].mean():.3f}")
print(f"    knowledge_oracle alone: {know['knowledge_oracle'].mean():.3f}")
print(f"  => Both_blind UNDERPERFORMS knowledge_blind alone (interference from reasoning scaffold)")

# --- 10. Perfect recovery vs partial in stochastic ---
print("\n\n10. STOCHASTIC RECOVERY GRADIENT")
print("-" * 50)
stoch = labels[labels["label_3"] == "stochastic"]
print(f"  100% recovery (8/8): {(stoch['control'] == 1.0).sum()}/{len(stoch)} ({(stoch['control'] == 1.0).mean()*100:.0f}%)")
print(f"  87.5% (7/8):         {(stoch['control'] == 0.875).sum()}/{len(stoch)}")
print(f"  75% (6/8):           {(stoch['control'] == 0.75).sum()}/{len(stoch)}")
print(f"  62.5% (5/8):         {(stoch['control'] == 0.625).sum()}/{len(stoch)}")
print(f"  50% (4/8):           {(stoch['control'] == 0.5).sum()}/{len(stoch)}")
print(f"  Distribution: {stoch['control'].describe().to_dict()}")
