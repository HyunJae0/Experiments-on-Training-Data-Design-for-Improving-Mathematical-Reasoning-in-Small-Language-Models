import json
import re
from collections import Counter
from statistics import fmean

from utils import DATA_DIR, EXPERIMENTS, MODELS, RESULTS_DIR, read_jsonl

NAMES = {"math_1_5b": "Math 1.5B", "general_1_5b": "General 1.5B", "general_0_5b": "General 0.5B"}
LABELS = {
    "q4096_s1": "(1) Baseline", "q8192_s1": "(2) More Problems, 2x", "q12288_s1": "(3) More Problems, 3x",
    "q16384_s1": "(4) More Problems, 4x", "q4096_s2": "(5) More Solutions, 2x",
    "q4096_s3": "(6) More Solutions, 3x", "q4096_s4": "(7) More Solutions, 4x",
    "L1": "Long", "S1": "Short", "SB": "Repeated Short", "T72": "72B Teacher", "T3": "3B Teacher",
}
WAIT = re.compile(r"\bwait\b", re.IGNORECASE)


def table(title: str, header: list[str], rows: list[list]) -> None:
    print(f"\n### {title}\n\n| " + " | ".join(header) + " |\n|" + "---|" * len(header))
    for row in rows:
        print("| " + " | ".join(str(cell) for cell in row) + " |")


def is_correct(record: dict) -> bool:
    boxed = "\\boxed" in record["prediction"] or "\\fbox" in record["prediction"]
    return bool(record["correct"]) and (not record["hit_max_new_tokens"] or boxed)


def main() -> None:
    files = {c: DATA_DIR / e / c for e, conditions in EXPERIMENTS.items() for c in conditions}
    data = {c: read_jsonl(path.with_suffix(".jsonl")) for c, path in files.items()}
    steps = {c: len(json.loads(path.with_name(f"{c}_schedule.json").read_text(encoding="utf-8"))) for c, path in files.items()}
    stats = json.loads((DATA_DIR / "stats.json").read_text(encoding="utf-8"))
    records = {
        (m, s): sorted(read_jsonl(RESULTS_DIR / m / s / "records.jsonl"), key=lambda r: r["dataset_index"])
        for m in MODELS for s in ["base", *data]
    }
    right = {key: [is_correct(r) for r in rows] for key, rows in records.items()}
    count = {key: sum(values) for key, values in right.items()}
    names = [NAMES[m] for m in MODELS]

    def unique(c):
        return len({row["problem"] for row in data[c]})

    def tokens(c):
        return sum(row["supervised_tokens"] for row in data[c])

    def transitions(m, s):
        pairs = list(zip(right[m, "base"], right[m, s]))
        recovery = sum(not before and after for before, after in pairs)
        forgetting = sum(before and not after for before, after in pairs)
        return [recovery, forgetting, f"{recovery - forgetting:+d}"]

    def transition_table(experiment):
        table("Recovery and Forgetting", ["Model", "Setting", "Recovery", "Forgetting", "Net Improvement"],
              [[NAMES[m], LABELS[c], *transitions(m, c)] for m in MODELS for c in EXPERIMENTS[experiment]])

    print("## Before fine-tuning (MATH-500, 500 problems)\n")
    for m in MODELS:
        print(f"- {NAMES[m]}: {count[m, 'base']} ({count[m, 'base'] / 5:.1f}%)")

    exp1 = EXPERIMENTS["exp1"]
    print(f"\n## Experiment 1. More Problems vs. More Solutions\n\nCandidates after filtering: {stats['exp1_candidates']:,}")
    table("Settings", ["Setting", "# of Unique Problems", "# of Solutions per Problem", "Total Examples"],
          [[LABELS[c], f"{unique(c):,}", len(data[c]) // unique(c), f"{len(data[c]):,}"] for c in exp1])
    table("Correct answers", ["Setting", *names],
          [["Before Finetuning", *(count[m, "base"] for m in MODELS)]] + [[LABELS[c], *(count[m, c] for m in MODELS)] for c in exp1])
    table("Same budget: More Problems minus More Solutions", ["Comparison", "Total Examples", *names],
          [[f"{LABELS[p][:3]} - {LABELS[s][:3]}", f"{len(data[p]):,}", *(f"{count[m, p] - count[m, s]:+d}" for m in MODELS)]
           for p, s in (("q8192_s1", "q4096_s2"), ("q12288_s1", "q4096_s3"), ("q16384_s1", "q4096_s4"))])
    transition_table("exp1")

    exp2 = EXPERIMENTS["exp2"]
    exposures = Counter(Counter(row["problem"] for row in data["SB"]).values())
    print("\n## Experiment 2. Long vs. Short")
    table("Settings", ["Setting", "Total Supervised Tokens", "Optimizer Steps"], [[LABELS[c], f"{tokens(c):,}", steps[c]] for c in exp2])
    print("\nRepeated Short: " + ", ".join(f"{n:,} problems x{k}" for k, n in sorted(exposures.items()))
          + f"; supervised-token difference from Long: {tokens('L1') - tokens('SB'):,}")
    table("Accuracy", ["Student Model", "Before Fine-tuning", "Long", "Short", "Repeated Short"],
          [[NAMES[m], *(f"{count[m, s] / 5:.1f}%" for s in ("base", *exp2))] for m in MODELS])

    def mean_tokens(m, s):
        return fmean(r["generated_tokens"] for r in records[m, s])

    def hits(m, s):
        n = sum(r["hit_max_new_tokens"] for r in records[m, s])
        return f"{n} ({n / 5:.1f}%)"

    table("Responses", ["Student Model", "Setting", "Mean Generated Tokens", "Shorter than Long", "Reached 2,048 Tokens", "Contain 'wait'"],
          [[NAMES[m], LABELS[s], f"{mean_tokens(m, s):.1f}", "" if s == "L1" else f"{1 - mean_tokens(m, s) / mean_tokens(m, 'L1'):.1%}",
            hits(m, s), sum(bool(WAIT.search(r["prediction"])) for r in records[m, s])]
           for m in MODELS for s in exp2])
    transition_table("exp2")

    exp3 = EXPERIMENTS["exp3"]
    print("\n## Experiment 3. Larger vs. Smaller Teacher")
    table("Settings", ["Teacher size", "# of Unique Problems", "# of Solutions per Problem", "Total Supervised Tokens",
                       "Mean Sequence Length (Tokens)", "Optimizer Steps"],
          [[c[1:] + "B", f"{unique(c):,}", len(data[c]) // unique(c), f"{tokens(c):,}", f"{tokens(c) / len(data[c]):.2f}", steps[c]]
           for c in exp3])
    print("\nMean Sequence Length counts the supervised tokens (solution + EOS) per example, without the prompt.")
    table("Correct answers", ["Student Model", "Before Fine-tuning", *(LABELS[c] for c in exp3)],
          [[NAMES[m], *(count[m, s] for s in ("base", *exp3))] for m in MODELS])
    table("Gain over before fine-tuning", ["Student Model", *(LABELS[c] for c in exp3)],
          [[NAMES[m], *(f"{count[m, c] - count[m, 'base']:+d}" for c in exp3)] for m in MODELS])
    transition_table("exp3")
    agreement = []
    for m in MODELS:
        pairs = Counter(zip(right[m, "T72"], right[m, "T3"]))
        agreement.append([NAMES[m], pairs[True, True], pairs[True, False], pairs[False, True], pairs[False, False],
                          pairs[True, False] + pairs[False, True]])
    table("Per-problem results", ["Student Model", "Both Correct", "Only 72B Correct", "Only 3B Correct", "Both Incorrect", "Different"], agreement)

    short = {row["problem"]: row["generated_solution"] for row in data["S1"]}
    common = sum(row["problem"] in short for row in data["T72"])
    print(f"\nTraining problems in both Short (Exp 2) and Exp 3: {common:,} "
          f"({common / len(data['T72']):.2%} of Exp 3, {common / len(short):.2%} of Short)")
    for c in exp3:
        same = sum(short.get(row["problem"]) == row["generated_solution"] for row in data[c])
        print(f"Identical solution strings, Short and {LABELS[c]}: {same}")

    retention = stats["length_retention"]
    table("Appendix: maximum sequence length (Experiment 1 data)", ["Maximum Sequence Length", "Retained Examples", "Excluded Examples", "Retention Rate"],
          [[f"{int(limit):,}", f"{kept:,}", f"{retention['examples'] - kept:,}", f"{kept / retention['examples']:.3%}"]
           for limit, kept in retention["kept"].items()])


if __name__ == "__main__":
    main()
