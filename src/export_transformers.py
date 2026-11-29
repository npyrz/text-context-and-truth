"""Add the transformer runs to results/runs.csv and results/predictions/, scored by evaluate.py.

  python export_transformers.py

finetune_transformer.py saves each run as results/transformers/<run>.json with the test
predictions in test-set order. This puts them in the shared format so tables can be built from
runs.csv alone. Rerunning replaces the same rows.

Which runs: 6-way only (binary-task runs are left out; runs.csv has binary F1 for every run),
each model at its chosen learning rate (best text-only official validation macro-F1, same
rule as summarize_results and bias.py), diverged runs (val macro-F1 < 0.10) left out.
history: none (text), raw, corrected (own label removed, still leaky), clean.
The ablation field 'credit' is called 'history' here, as in the LR runs.
"""
import json
from pathlib import Path

from sklearn.metrics import f1_score

from data import load_splits
from evaluate import evaluate

ROOT = Path(__file__).resolve().parent.parent
DIVERGED = 0.10


def main():
    runs = [json.loads(f.read_text()) for f in sorted((ROOT / "results" / "transformers").glob("*.json"))]
    runs = [r for r in runs if r["args"]["task"] == "6way" and r["val_macro_f1"] >= DIVERGED]
    tests = {s: load_splits(s)[2].reset_index(drop=True) for s in ["official", "disjoint"]}
    seen = set()
    for model in sorted({r["args"]["model"] for r in runs}):
        mine = [r for r in runs if r["args"]["model"] == model]
        base = [r for r in mine if r["args"]["meta"] == "none" and r["args"]["split"] == "official"]
        lr = max(base, key=lambda r: r["val_macro_f1"])["args"]["lr"]
        for r in mine:
            a = r["args"]
            if a["lr"] != lr:
                continue
            history = ("none" if a["meta"] == "none" else "raw" if a.get("raw_credit")
                       else "clean" if a.get("clean_credit") else "corrected")
            drop = a.get("drop") or "none"
            info = {"model": model.split("/")[-1], "input": "text" if a["meta"] == "none" else "text+meta",
                    "history": history, "dropped": "history" if drop == "credit" else drop,
                    "split": a["split"], "shots": 0, "seed": a["seed"]}
            key = tuple(info.values())
            assert key not in seen, f"two runs map to {key}"
            seen.add(key)
            te = tests[a["split"]]
            # predictions are in test-set order; check they reproduce the saved score
            assert abs(f1_score(te.y, r["test_pred"], average="macro") - r["macro_f1"]) < 1e-6, r["run"]
            evaluate(info, ids=te.id, y_true=te.y, y_pred=r["test_pred"])
    print(f"{len(seen)} transformer runs in runs.csv")


if __name__ == "__main__":
    main()
