"""Score the recorded six-shot web chat evaluation and matched local predictions."""

import csv
from pathlib import Path

from evaluate import scores

RESULTS = Path(__file__).resolve().parent.parent / "results"
SUBSET = RESULTS / "chat_subset"
SPLITS = ("official", "disjoint")
CONDITIONS = ("text", "metadata")
WEB_MODELS = {"claude": "Claude Sonnet 5.5", "chatgpt": "GPT-6.2 Sol"}
LOCAL_MODELS = ("llm-qwen3-1.7b", "llm-granite4-micro")


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def score_run(model, protocol, effort, split, condition, actual, pred):
    return {
        "model": model, "protocol": protocol, "effort": effort, "split": split,
        "input": condition, "shots": 6, "n": len(actual),
        "correct": sum(y == p for y, p in zip(actual, pred)),
        "unparseable": pred.count("unparseable"),
        **scores(actual, pred),
    }


def score_chat_subset():
    samples = read_csv(SUBSET / "items.csv")
    runs, comparisons = [], []
    for split in SPLITS:
        items = [row for row in samples if row["split"] == split]
        ids = [row["id"] for row in items]
        source_ids = [row["statement_id"] for row in items]
        actual = [row["true_label"] for row in items]
        if len(ids) != 60 or len(set(ids)) != 60 or len(set(source_ids)) != 60:
            raise ValueError(f"Expected 60 distinct claims for {split}")

        for model_key in (*WEB_MODELS, *LOCAL_MODELS):
            pair = {}
            for condition in CONDITIONS:
                if model_key in WEB_MODELS:
                    path = SUBSET / "predictions" / f"{model_key}-{split}-{condition}-6shot.csv"
                    records = read_csv(path)
                    by_id = {row["id"]: row["pred_label"] for row in records}
                    if len(records) != 60 or set(by_id) != set(ids):
                        raise ValueError(f"{path.name} must contain exactly the matched test IDs")
                    row = score_run(WEB_MODELS[model_key], "web chat, 60 claims in one message",
                                    "Medium", split, condition, actual, [by_id[x] for x in ids])
                else:
                    variant = "text+meta_clean" if condition == "metadata" else "text_none"
                    path = RESULTS / "predictions" / f"{model_key}_{variant}_none_{split}_6_0.csv"
                    by_id = {row["id"]: row for row in read_csv(path)}
                    ordered = [by_id[identifier] for identifier in source_ids]
                    if [row["true_label"] for row in ordered] != actual:
                        raise ValueError(f"{path.name} does not match the subset labels")
                    row = score_run(model_key, "local Ollama, one claim per request", "",
                                    split, condition, actual, [row["pred_label"] for row in ordered])

                runs.append(row)
                pair[condition] = row

            text, metadata = pair["text"], pair["metadata"]
            comparison = {"split": split, "model": text["model"], "protocol": text["protocol"],
                          "n": text["n"], "text_correct": text["correct"],
                          "metadata_correct": metadata["correct"]}
            for metric in ("accuracy", "macro_f1", "binary_macro_f1"):
                comparison[f"text_{metric}"] = text[metric]
                comparison[f"metadata_{metric}"] = metadata[metric]
                comparison[f"delta_{metric}"] = round(metadata[metric] - text[metric], 6)
            comparisons.append(comparison)

    write_csv(SUBSET / "runs.csv", runs)
    write_csv(SUBSET / "comparison.csv", comparisons)
    print(f"Scored {len(runs)} matched subset runs")


if __name__ == "__main__":
    score_chat_subset()
