"""Build the primary LIAR result tables, paired bootstrap, and figures.

Run with python src/prepare_results.py after placing the original LIAR TSVs in
data/raw/. Transformer exports are matched to the canonical test order and
validated against their saved scores before shared scoring.
"""
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from data import LABELS, load_splits
from evaluate import UNPARSEABLE, evaluate, rebuild, scores, to_ids

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
PREDICTIONS = RESULTS / "predictions"
TABLES = ROOT / "report" / "tables"
FIGURES = ROOT / "report" / "figures"
SPLITS = ("official", "disjoint")
SEEDS = (412, 413, 414)
RESAMPLES = 1000
BOOTSTRAP_SEED = 412
# Learning rates selected on validation by the transformer team.
LEARNING_RATES = {"roberta-base": 2e-5, "roberta-large": 1e-5}
MODEL_NAMES = {
    "lr": "TF-IDF + LR", "roberta-base": "RoBERTa-base",
    "roberta-large": "RoBERTa-large", "llm-qwen3-1.7b": "Qwen3 1.7B",
    "llm-granite4-micro": "Granite 4.0 Micro",
}
INPUT_NAMES = {"text": "Text", "text+meta": "Text + metadata"}
SPLIT_NAMES = {"official": "Official", "disjoint": "Speaker-disjoint"}
METRICS = {
    "accuracy": "Accuracy", "macro_f1": "Macro-F1", "weighted_f1": "Weighted F1",
    "binary_macro_f1": "Binary F1",
}
TEX_END = r" \\"
BLUE, ORANGE = "#176589", "#b45228"


def import_transformers(tests):
    selected = {}
    for path in sorted((RESULTS / "transformers").glob("roberta-*.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        args = run["args"]
        model, split, seed = args["model"], args["split"], args["seed"]
        if (
            args["task"] != "6way" or args["drop"] or args.get("raw_credit")
            or args["lr"] != LEARNING_RATES.get(model) or run["val_macro_f1"] < 0.10
        ):
            continue
        if args["meta"] == "none":
            inp, history = "text", "none"
        elif args["meta"] == "all" and args.get("clean_credit"):
            inp, history = "text+meta", "clean"
        else:
            continue
        key = (model, split, inp, seed)
        if key in selected:
            raise ValueError(f"Duplicate transformer setting {key}")
        actual, pred = tests[split], run["test_pred"]
        if len(actual) != len(pred):
            raise ValueError(f"{path.name} has the wrong number of predictions")
        aligned = scores(actual.label, pred)
        for field, saved_field in (("accuracy", "acc"), ("macro_f1", "macro_f1"),
                                   ("weighted_f1", "weighted_f1")):
            if abs(aligned[field] - run[saved_field]) > 0.00000051:
                raise ValueError(f"{path.name} does not reproduce {field} in canonical test order")
        info = {"model": model, "input": inp, "history": history, "dropped": "none",
                "split": split, "shots": 0, "seed": seed}
        selected[key] = (info, actual, pred)

    expected = {(model, split, inp, seed) for model in LEARNING_RATES for split in SPLITS
                for inp in INPUT_NAMES for seed in SEEDS}
    if selected.keys() != expected:
        raise ValueError(f"Unexpected transformer grid. Missing {expected - selected.keys()}, "
                         f"extra {selected.keys() - expected}")
    for info, actual, pred in selected.values():
        evaluate(info, actual.id, actual.label, pred)


def read_predictions(name, test):
    pred = pd.read_csv(PREDICTIONS / f"{name}.csv", dtype=str).set_index("id")
    expected_ids = pd.Index(test.id)
    if not pred.index.is_unique or set(pred.index) != set(expected_ids):
        raise ValueError(f"{name} does not cover the canonical test IDs exactly")
    pred = pred.loc[expected_ids]
    if pred.true_label.tolist() != test.label.tolist():
        raise ValueError(f"{name} does not match the canonical labels")
    return pred.pred_label.to_numpy()


def write_tex(path, columns, rows, alignment):
    lines = [f"\\begin{{tabular}}{{{alignment}}}", r"\toprule", " & ".join(columns) + TEX_END,
             r"\midrule", *(" & ".join(row) + TEX_END for row in rows),
             r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def model_label(model):
    return MODEL_NAMES.get(model, model.removeprefix("llm-"))


def comparison_tables(runs):
    models = runs.model.isin(MODEL_NAMES) | runs.model.str.startswith("llm-")
    full = runs[(runs.dropped == "none") & models]
    full = full[((full.input == "text") & (full.history == "none"))
                | ((full.input == "text+meta") & (full.history == "clean"))]
    rows = []
    for (model, inp, history, split, shots), group in full.groupby(
        ["model", "input", "history", "split", "shots"], sort=False,
    ):
        stats = {"model": model, "input": inp, "history": history, "split": split,
                 "shots": int(shots), "n_seeds": len(group)}
        for metric in METRICS:
            stats[f"{metric}_mean"] = group[metric].mean()
            stats[f"{metric}_sd"] = group[metric].std()
        rows.append(stats)

    result = pd.DataFrame(rows)
    model_order = {model: index for index, model in enumerate(MODEL_NAMES)}
    result = result.assign(order=result.model.map(model_order).fillna(len(model_order))).sort_values(
        ["split", "order", "model", "shots", "input"], ascending=[False, True, True, True, True],
    ).drop(columns="order")
    result.to_csv(RESULTS / "model_comparison.csv", index=False, float_format="%.6f")

    for split, group in result.groupby("split"):
        best = group.macro_f1_mean.max()
        lines = []
        for row in group.to_dict("records"):
            shots = str(row["shots"]) if row["model"].startswith("llm-") else "--"
            line = [model_label(row["model"]), INPUT_NAMES[row["input"]], shots]
            for metric in METRICS:
                mean, sd = row[f"{metric}_mean"], row[f"{metric}_sd"]
                value = f"{mean:.3f}" if pd.isna(sd) else f"{mean:.3f} \\pm {sd:.3f}"
                if metric == "macro_f1" and mean == best:
                    value = rf"\mathbf{{{value}}}"
                line.append("$" + value + "$")
            lines.append(line)
        write_tex(TABLES / f"models_{split}.tex", ["Model", "Input", "Shots", *METRICS.values()],
                  lines, "llrrrrr")
    return full, result


def paired_bootstrap(runs, tests):
    conditions = (("roberta-base", "text"), ("roberta-base", "text+meta"),
                  ("roberta-large", "text"))
    contrasts = ("Metadata gain", "Scale gain", "Metadata minus scale")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    rows = []

    for split in SPLITS:
        test = tests[split]
        actual = np.asarray(to_ids(test.label))
        aligned = []
        for model, inp in conditions:
            group = runs[(runs.model == model) & (runs.input == inp) & (runs.split == split)]
            group = group.sort_values("seed")
            if tuple(group.seed) != SEEDS:
                raise ValueError(f"Missing matched seeds for {(model, inp, split)}")
            aligned.extend(to_ids(read_predictions(run, test)) for run in group.run_name)
        n_labels = len(LABELS)
        # An encoded outcome is a cell of the six-by-six confusion matrix.
        outcomes = actual * n_labels + np.asarray(aligned)

        def differences(indices):
            macro = []
            for cells in outcomes:
                matrix = np.bincount(cells[indices], minlength=n_labels**2).reshape(n_labels, n_labels)
                counts = matrix.sum(axis=0) + matrix.sum(axis=1)
                f1 = np.divide(2 * matrix.diagonal(), counts, out=np.zeros(n_labels), where=counts > 0)
                macro.append(f1.mean())
            base, metadata, large = np.asarray(macro).reshape(len(conditions), len(SEEDS)).mean(axis=1)
            return np.array([metadata - base, large - base, metadata - large])

        estimate = differences(np.arange(len(actual)))
        samples = np.array([differences(rng.integers(len(actual), size=len(actual))) for _ in range(RESAMPLES)])
        lower, upper = np.percentile(samples, [2.5, 97.5], axis=0)
        for contrast, point, lo, hi in zip(contrasts, estimate, lower, upper):
            rows.append({"split": split, "contrast": contrast, "macro_f1_difference": point,
                         "ci_low": lo, "ci_high": hi, "n_test": len(actual),
                         "n_seeds": len(SEEDS), "resamples": RESAMPLES,
                         "bootstrap_seed": BOOTSTRAP_SEED})

    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "paired_bootstrap.csv", index=False, float_format="%.6f")
    lines = [[SPLIT_NAMES[r.split], r.contrast, "$" + f"{r.macro_f1_difference:+.3f}" + "$",
              f"$[{r.ci_low:+.3f},\\ {r.ci_high:+.3f}]$"] for r in table.itertuples()]
    write_tex(TABLES / "paired_bootstrap.tex", ["Split", "Contrast", "Macro-F1 difference", "95\\% CI"],
              lines, "llrr")
    print(table.to_string(index=False))


def representative_runs(runs, comparison):
    official = comparison[comparison.split == "official"]
    selected = []
    for inp in INPUT_NAMES:
        best = official[official.input == inp].sort_values("macro_f1_mean", ascending=False).iloc[0]
        group = runs[(runs.split == "official") & (runs.model == best.model) & (runs.input == inp)
                     & (runs.history == best.history) & (runs.shots == best.shots)]
        group = group.assign(distance=(group.macro_f1 - best.macro_f1_mean).abs())
        selected.append(group.sort_values(["distance", "seed"]).iloc[0])
    return selected


def save_plot(fig, name):
    fig.savefig(FIGURES / f"{name}.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def prediction_figures(selected, official):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.3), layout="constrained")
    descriptions = []
    for ax, row in zip(axes, selected):
        pred = read_predictions(row.run_name, official)
        labels = LABELS + ([UNPARSEABLE] if UNPARSEABLE in pred else [])
        matrix = confusion_matrix(official.label, pred, labels=labels)[:len(LABELS)]
        percent = 100 * matrix / matrix.sum(axis=1, keepdims=True)
        image = ax.imshow(percent, cmap="Blues", vmin=0, vmax=100)
        for (i, j), value in np.ndenumerate(percent):
            ax.text(j, i, f"{value:.0f}", ha="center", va="center", fontsize=7,
                    color="white" if value >= 56 else "#152331")
        desc = f"{model_label(row.model)} | {INPUT_NAMES[row.input]}"
        descriptions.append(desc)
        ax.set_title(f"{desc}\nSeed {row.seed}", fontsize=9)
        ax.set_xticks(range(len(labels)), labels, rotation=37, ha="right")
        ax.set_yticks(range(len(LABELS)), LABELS)
        ax.set_xlabel("Predicted label")
    axes[0].set_ylabel("True label")
    fig.colorbar(image, ax=axes, shrink=0.8, label="Share of true-label rows (%)")
    save_plot(fig, "confusion_matrices")

    fig, axes = plt.subplots(2, 1, figsize=(7.0, 3.7), sharex=True, sharey=True, layout="constrained")
    x = np.arange(len(LABELS))
    maximum = max(row[f"{metric}_{label}"] for row in selected
                  for metric in ("precision", "recall") for label in LABELS)
    top = min(1, max(0.4, np.ceil((maximum + 0.08) * 5) / 5))
    for ax, measure in zip(axes, ("precision", "recall")):
        for offset, color, row, title in zip((-0.2, 0.2), (BLUE, ORANGE), selected, descriptions):
            ax.bar(x + offset, [row[f"{measure}_{label}"] for label in LABELS], width=0.36,
                   color=color, label=f"{title} (seed {row.seed})")
        ax.set_ylabel(measure.capitalize())
        ax.set_ylim(0, top)
        ax.grid(axis="y", color="#e2e8ee")
        ax.set_axisbelow(True)
    axes[0].legend(loc="upper center", ncol=2, frameon=False, fontsize=7)
    axes[-1].set_xticks(x, LABELS)
    save_plot(fig, "precision_recall")


def ablation_figure():
    data = pd.read_csv(RESULTS / "ablation_lr.csv")
    fig, ax = plt.subplots(figsize=(4.8, 2.8), layout="constrained")
    fields = ("party", "job", "state", "context", "history")
    x = np.arange(len(fields))
    for offset, color, split in zip((-0.2, 0.2), (BLUE, ORANGE), SPLITS):
        rows = data[data.split == split].set_index("dropped")
        drop = rows.loc["none", "macro_f1"] - rows.loc[list(fields), "macro_f1"]
        ax.bar(x + offset, drop, width=0.36, color=color, label=SPLIT_NAMES[split])
    ax.set_title("Logistic regression with clean metadata", fontsize=10)
    ax.set_ylabel("Macro-F1 drop after removal")
    ax.set_xlabel("Field removed")
    ax.set_xticks(x, [field.capitalize() for field in fields])
    ax.axhline(0, color="#14202c", linewidth=0.8)
    ax.grid(axis="y", color="#e2e8ee")
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8)
    save_plot(fig, "lr_ablation")


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42})
    tests = {split: load_splits(split)[2] for split in SPLITS}
    import_transformers(tests)
    runs = rebuild()
    full, comparison = comparison_tables(runs)
    paired_bootstrap(full, tests)
    prediction_figures(representative_runs(full, comparison), tests["official"])
    ablation_figure()


if __name__ == "__main__":
    main()
