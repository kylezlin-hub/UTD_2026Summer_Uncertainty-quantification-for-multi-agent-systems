"""Check majority-vote accuracy at each debate round for Qwen 7B and Llama 8B."""
import openpyxl
from collections import Counter, defaultdict
from pathlib import Path

QWEN_DIR = Path(r"C:\Proj1\Knowledge_vs_Reasoning\local\data\debate_local_7b\runs")
LLAMA_DIR = Path(r"C:\Proj1\Knowledge_vs_Reasoning\local\data\debate_llama_8b\runs")

QWEN_WORKBOOKS = [
    ("mmlu", "mmlu_seed_7", "debate_local_7b_mmlu_s7.xlsx"),
    ("mmlu", "mmlu_seed_17", "debate_local_7b_mmlu_s17.xlsx"),
    ("mmlu", "mmlu_seed_42", "debate_local_7b_mmlu_s42.xlsx"),
    ("mmlu-pro", "mmlu-pro_seed_7", "debate_local_7b_mmlu-pro_s7.xlsx"),
    ("mmlu-pro", "mmlu-pro_seed_17", "debate_local_7b_mmlu-pro_s17.xlsx"),
    ("mmlu-pro", "mmlu-pro_seed_42", "debate_local_7b_mmlu-pro_s42.xlsx"),
    ("gpqa", "gpqa_seed_7", "debate_local_7b_gpqa_s7.xlsx"),
    ("gpqa", "gpqa_seed_17", "debate_local_7b_gpqa_s17.xlsx"),
    ("gpqa", "gpqa_seed_42", "debate_local_7b_gpqa_s42.xlsx"),
]

LLAMA_WORKBOOKS = [
    ("mmlu", "mmlu_seed_7", "debate_local_7b_mmlu_s7.xlsx"),
    ("mmlu-pro", "mmlu-pro_seed_7", "debate_local_7b_mmlu-pro_s7.xlsx"),
    ("gpqa", "gpqa_seed_7", "debate_local_7b_gpqa_s7.xlsx"),
]


def compute_round_accuracy(runs_dir, workbooks, model_name):
    """Compute majority-vote accuracy at each round."""
    # round -> list of (is_correct) across all questions
    round_results = defaultdict(list)

    for ds, subdir, fname in workbooks:
        path = runs_dir / subdir / fname
        if not path.exists():
            print(f"  [skip] {path}")
            continue

        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        ws = wb["Round_State"]
        headers = [cell.value for cell in next(ws.iter_rows(min_row=1, max_row=1))]

        qno_idx = headers.index("question_no")
        round_idx = headers.index("round")
        agent_idx = headers.index("agent")
        answer_idx = headers.index("answer")
        correct_idx = headers.index("correct_answer")

        # Collect all answers: {(qno, round): [answers]}
        answers_by_qr = defaultdict(list)
        correct_answers = {}

        for row in ws.iter_rows(min_row=2, values_only=True):
            qno = row[qno_idx]
            rnd = row[round_idx]
            ans = str(row[answer_idx]).strip().upper() if row[answer_idx] else None
            corr = str(row[correct_idx]).strip().upper() if row[correct_idx] else None
            correct_answers[qno] = corr
            if ans:
                answers_by_qr[(qno, rnd)].append(ans)

        wb.close()

        # For each question, compute majority vote at each round
        questions = set(qno for (qno, _) in answers_by_qr.keys())
        rounds = sorted(set(rnd for (_, rnd) in answers_by_qr.keys()))

        for qno in questions:
            corr = correct_answers.get(qno)
            if not corr:
                continue
            for rnd in rounds:
                agents_answers = answers_by_qr.get((qno, rnd), [])
                if not agents_answers:
                    continue
                majority = Counter(agents_answers).most_common(1)[0][0]
                round_results[rnd].append(majority == corr)

    # Print results
    print(f"\n{'='*60}")
    print(f"  {model_name} — Majority-vote accuracy by round")
    print(f"{'='*60}")
    print(f"  {'Round':<8} {'Correct':<10} {'Total':<10} {'Accuracy':<10}")
    print(f"  {'-'*38}")
    for rnd in sorted(round_results.keys()):
        results = round_results[rnd]
        correct = sum(results)
        total = len(results)
        acc = correct / total if total > 0 else 0
        print(f"  {rnd:<8} {correct:<10} {total:<10} {acc:.1%}")

    # Also show change from R1 to final
    rounds_sorted = sorted(round_results.keys())
    if len(rounds_sorted) >= 2:
        r1 = rounds_sorted[0]
        rf = rounds_sorted[-1]
        r1_acc = sum(round_results[r1]) / len(round_results[r1])
        rf_acc = sum(round_results[rf]) / len(round_results[rf])
        delta = rf_acc - r1_acc
        print(f"\n  R1 -> R{rf} change: {delta:+.1%} ({r1_acc:.1%} -> {rf_acc:.1%})")


print("Checking per-round majority-vote accuracy...")
print("(Does debate improve accuracy over rounds?)")

compute_round_accuracy(QWEN_DIR, QWEN_WORKBOOKS, "Qwen 2.5 7B (3 seeds × 3 datasets = 900 questions)")
compute_round_accuracy(LLAMA_DIR, LLAMA_WORKBOOKS, "Llama 3.1 8B (1 seed × 3 datasets = 300 questions)")
