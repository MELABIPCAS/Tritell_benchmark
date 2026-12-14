"""Reproduce the two matched Part B Qwen evaluations from released predictions."""
import csv
from pathlib import Path
from sklearn.metrics import f1_score

RESULTS = Path(__file__).resolve().parents[2] / "results" / "exp2_interview"


def load_predictions():
    predictions = {}
    for filename, prefix in [("qwen_zeroshot_results.csv", ""),
                             ("qwen_sft_preds_matched.csv", "LoRA-")]:
        with (RESULTS / filename).open(encoding="utf-8-sig") as source:
            for row in csv.DictReader(source):
                if row["split"] != "test" or row["pred3"] not in {"CS", "JQ", "ZQ"}:
                    continue
                key = (row["seg_id"], row["subject_id"], row["strategy_code"])
                condition = prefix + row["condition"]
                group = predictions.setdefault(condition, {})
                if key in group:
                    raise ValueError(f"Duplicate prediction for {key} in {condition}")
                group[key] = row["pred3"]
    return predictions


def evaluate():
    predictions = load_predictions()
    for conditions, n, people in [
        (["V", "AV", "AVP"], 45, 8),
        (["V", "AV", "AVP", "A", "LoRA-AV", "LoRA-AVP"], 24, 7),
    ]:
        keys = sorted(set.intersection(*(set(predictions[c]) for c in conditions)))
        if len(keys) != n or len({k[1] for k in keys}) != people:
            raise ValueError(f"Unexpected sample for {conditions}")
        target = [k[2] for k in keys]
        print(f"{n} clips, {people} participants (binary / three strategies)")
        for condition in conditions:
            pred = [predictions[condition][k] for k in keys]
            binary = f1_score([x == "CS" for x in target], [x == "CS" for x in pred],
                              average="macro")
            three = f1_score(target, pred, average="macro")
            print(f"{condition}: {binary:.3f} / {three:.3f}")


if __name__ == "__main__":
    evaluate()
