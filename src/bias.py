"""Party bias analysis. Takes a few seconds.

  python bias.py

Do the models make more mistakes on statements by Republicans or by Democrats, and does adding
metadata make that gap bigger? Statements are grouped by party: republican, democrat, other
(everything else, including 'none'). For each model, input and split, per party:

  macro_f1     6-way macro-F1 on that party's test statements
  false_flag   share of true-leaning statements (half-true or above) predicted false-leaning
  miss         share of false-leaning statements predicted true-leaning
  false_share  share of that party's test statements that are false-leaning (the base rate)

Runs compared: text only vs. text + metadata with the clean history (the leak-free version).
LR also gets text + metadata with raw history, to show what the leak does to the gap.
LR predictions come from results/predictions/, transformer predictions from the test_pred
list in results/transformers/*.json (seeds averaged, diverged runs left out). Any model with
both conditions on a split is included, so RoBERTa-large shows up once its clean runs exist.

The R-D gap rows give republican minus democrat, with a 95% bootstrap interval (statements
resampled within each party, 2000 times, seeds averaged inside each resample).

Writes results/bias.csv, results/bias_gap.csv and report/figures/bias.pdf (+ .png).
"""
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from data import LABELS, load_splits

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS, FIGURES = ROOT / "results", ROOT / "report" / "figures"
PARTIES = ["republican", "democrat", "other"]
SPLITS = ["official", "disjoint"]
DIVERGED = 0.10        # val macro-F1 below this = collapsed to one class (same rule as summarize_results)
N_BOOT, SEED = 2000, 412
TRUE_LEANING = 3       # label index >= 3 (half-true, mostly-true, true)


def party_group(p):
    return p if p in ("republican", "democrat") else "other"


def lr_runs():
    """(model, input, history, split) -> [pred array in test order]."""
    out = {}
    for split in SPLITS:
        for inp, hist in [("text", "none"), ("text+meta", "clean"), ("text+meta", "raw")]:
            f = RESULTS / "predictions" / f"lr_{inp}_{hist}_none_{split}_0_0.csv"
            if f.exists():
                p = pd.read_csv(f)
                out[("lr", inp, hist, split)] = [(p.id.to_numpy(), p.pred_label.map(LABELS.index).to_numpy())]
    return out


def transformer_runs(tests):
    """Seed runs of each transformer at its chosen learning rate (best text-only val macro-F1)."""
    runs = [json.loads(f.read_text()) for f in sorted((RESULTS / "transformers").glob("*.json"))]
    runs = [r for r in runs if r["args"]["task"] == "6way" and not r["args"]["drop"]
            and "test_pred" in r and r["val_macro_f1"] >= DIVERGED]
    out = {}
    for model in sorted({r["args"]["model"] for r in runs}):
        base = [r for r in runs if r["args"]["model"] == model and r["args"]["meta"] == "none"
                and r["args"]["split"] == "official"]
        if not base:
            continue
        lr = max(base, key=lambda r: r["val_macro_f1"])["args"]["lr"]
        for r in runs:
            a = r["args"]
            if a["model"] != model or a["lr"] != lr or a.get("raw_credit"):
                continue
            if a["meta"] == "none":
                key = (model, "text", "none", a["split"])
            elif a.get("clean_credit"):
                key = (model, "text+meta", "clean", a["split"])
            else:
                continue  # corrected history still leaks on the official split
            te = tests[a["split"]]
            pred = np.asarray(r["test_pred"])
            # the prediction list is in test-set order; check it reproduces the saved score
            got = f1_score(te.y, pred, average="macro")
            assert abs(got - r["macro_f1"]) < 1e-6, f"{r['run']}: predictions don't line up with test rows"
            out.setdefault(key, []).append((te.id.to_numpy(), pred))
    return out


def rates(y, p):
    t, pt = y >= TRUE_LEANING, p >= TRUE_LEANING
    return {"false_flag": float((t & ~pt).sum() / max(t.sum(), 1)),
            "miss": float((~t & pt).sum() / max((~t).sum(), 1))}


def score_party(te, seeds, mask):
    """Seed-averaged metrics on the rows in mask."""
    rows = []
    for ids, pred in seeds:
        assert (ids == te.id.to_numpy()).all()
        y, p = te.y.to_numpy()[mask], pred[mask]
        rows.append({"macro_f1": f1_score(y, p, average="macro", labels=range(6), zero_division=0), **rates(y, p)})
    return pd.DataFrame(rows).mean().to_dict()


def gap_ci(te, seeds, metric, rng):
    """Republican minus democrat for metric, with a bootstrap 95% interval."""
    y = te.y.to_numpy()
    idx = {g: np.flatnonzero(te.group.to_numpy() == g) for g in ("republican", "democrat")}
    preds = [p for _, p in seeds]

    def gap(ir, id_):
        return np.mean([rates(y[ir], p[ir])[metric] - rates(y[id_], p[id_])[metric] for p in preds])

    point = gap(idx["republican"], idx["democrat"])
    boots = [gap(rng.choice(idx["republican"], len(idx["republican"])),
                 rng.choice(idx["democrat"], len(idx["democrat"]))) for _ in range(N_BOOT)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return point, lo, hi


def main():
    tests = {}
    for split in SPLITS:
        te = load_splits(split)[2].reset_index(drop=True)
        te["group"] = te.party.map(party_group)
        tests[split] = te
    runs = {**lr_runs(), **transformer_runs(tests)}
    # keep a model on a split only if it has both text and text + meta (clean)
    runs = {k: v for k, v in runs.items()
            if (k[0], "text", "none", k[3]) in runs and (k[0], "text+meta", "clean", k[3]) in runs}

    rows, gaps = [], []
    rng = np.random.default_rng(SEED)
    for (model, inp, hist, split), seeds in sorted(runs.items()):
        te = tests[split]
        for g in PARTIES + ["all"]:
            mask = np.ones(len(te), bool) if g == "all" else (te.group == g).to_numpy()
            rows.append({"model": model, "input": inp, "history": hist, "split": split, "party": g,
                         "n": int(mask.sum()), "n_seeds": len(seeds),
                         "false_share": round(float((te.y.to_numpy()[mask] < TRUE_LEANING).mean()), 4),
                         **{k: round(v, 4) for k, v in score_party(te, seeds, mask).items()}})
        for metric in ["false_flag", "miss"]:
            point, lo, hi = gap_ci(te, seeds, metric, rng)
            gaps.append({"model": model, "input": inp, "history": hist, "split": split, "metric": metric,
                         "gap_r_minus_d": round(point, 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4)})

    df, gp = pd.DataFrame(rows), pd.DataFrame(gaps)
    df.to_csv(RESULTS / "bias.csv", index=False)
    gp.to_csv(RESULTS / "bias_gap.csv", index=False)
    pd.set_option("display.width", 200)
    print(df[df.party != "all"].to_string(index=False))
    print("\nRepublican minus democrat (95% bootstrap interval):\n" + gp.to_string(index=False))
    plot(df)


MODEL_NAMES = {"lr": "LR", "roberta-base": "RoBERTa-base", "roberta-large": "RoBERTa-large"}
COLORS = {"lr": "#257de0", "roberta-base": "#f47230", "roberta-large": "#00b894"}  # fixed slots, validated


def plot(df):
    d = df[(df.party != "all") & (df.history != "raw") & df.model.isin(COLORS)]
    series = [(m, inp) for m in COLORS for inp in ["text", "text+meta"]
              if ((d.model == m) & (d.input == inp)).any()]
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": "#666666",
                         "xtick.color": "#666666", "ytick.color": "#666666", "hatch.linewidth": 0.8})
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.4), sharey=True)
    width = 0.8 / len(series)
    for ax, split in zip(axes, SPLITS):
        for i, (m, inp) in enumerate(series):
            s = d[(d.model == m) & (d.input == inp) & (d.split == split)].set_index("party").reindex(PARTIES)
            x = np.arange(len(PARTIES)) + (i - (len(series) - 1) / 2) * width
            meta = inp == "text+meta"
            ax.bar(x, s.false_flag, width * 0.9, color="white" if meta else COLORS[m],
                   edgecolor=COLORS[m], hatch="////" if meta else None, linewidth=1,
                   label=f"{MODEL_NAMES[m]}, {'text + meta' if meta else 'text'}")
        ax.set_xticks(range(len(PARTIES)), [p.capitalize() for p in PARTIES])
        ax.set_title(f"{split.capitalize()} split", color="#191919", fontsize=9)
        ax.grid(axis="y", color="#e7e7e7", linewidth=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("False-flag rate")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=7, loc="lower center", ncol=len(series))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "bias.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / "bias.png", dpi=200, bbox_inches="tight")
    print(f"\nwrote {FIGURES / 'bias.pdf'}")


if __name__ == "__main__":
    main()
