"""Write every number in Om's report sections from the results files (never copy numbers by hand).

  python report_numbers.py

Reads results/data_stats.json, leak_check.json, runs.csv, ablation_lr.csv, bias.csv, bias_gap.csv,
results/transformers/*.json and the data itself. Writes report/numbers.tex (one \\newcommand per
number) and report/tables/*.tex (complete tabulars). report/om_sections.tex uses both.
Also writes report/om_sections.md, a readable Markdown copy of the sections with the same numbers.
Rerun after any result changes.
"""
import json
import re
import statistics
from pathlib import Path

import pandas as pd

from data import COUNT_COLS, LABELS, load_split, load_splits

ROOT = Path(__file__).resolve().parent.parent
R, REPORT = ROOT / "results", ROOT / "report"
TABLES = REPORT / "tables"
MACROS = {}
TABLE_MD = {}
SPLITS = [("official", "Off"), ("disjoint", "Disj")]
NL = " \\\\"  # LaTeX row end


def m(name, value):
    assert name.isalpha(), name
    MACROS[name] = value
    return value


def f3(x):
    return f"{x:.3f}"


def pct(x):
    return f"{x:.1f}"


def signed(x):
    return ("+" if x >= 0 else "$-$") + f"{abs(x):.3f}"


def comma(n):
    return f"{n:,}"


def write_table(name, spec, head, rows, foot=(), md_cols=()):
    """report/tables/<name>.tex as a complete tabular (an \\input of bare rows breaks \\midrule).
    Also keeps a Markdown version (md_cols = flat column names) for om_sections.md."""
    lines = [f"\\begin{{tabular}}{{{spec}}}", "\\toprule", *head, "\\midrule", *rows, *foot,
             "\\bottomrule", "\\end{tabular}"]
    (TABLES / f"{name}.tex").write_text("\n".join(lines) + "\n")
    body = [re.split(r"\s*&\s*", r.removesuffix(NL).strip()) for r in [*rows, *foot] if not r.startswith("\\")]
    md = ["| " + " | ".join(md_cols) + " |", "|" + "---|" * len(md_cols)]
    md += ["| " + " | ".join(tex_to_md(c).replace("*", "\\*") for c in cells) + " |" for cells in body]
    TABLE_MD[name] = "\n".join(md)


def dataset():
    s = json.loads((R / "data_stats.json").read_text())
    for part in ["train", "valid", "test"]:
        m(f"n{part.capitalize()}", comma(s["sizes"][part]))
        m(f"nDisj{part.capitalize()}", comma(s["disjoint_sizes"][part]))
    m("nTotal", comma(sum(s["sizes"].values())))
    m("wordsMean", s["stmt_words_mean"]); m("wordsMedian", s["stmt_words_median"])
    m("missJob", pct(s["missing_pct"]["job"])); m("missState", pct(s["missing_pct"]["state"]))
    m("missContext", pct(s["missing_pct"]["context"])); m("nPartyValues", s["n_party_values"])
    for p in ["republican", "democrat", "none"]:
        m(f"party{p.capitalize()}", comma(s["party_dist"][p]))
    m("dupRows", s["dup_rows_any"]); m("dupConflict", s["dup_statements_conflicting_labels"])
    m("dupTestInTrain", s["test_in_train_exact"]); m("dupValidInTrain", s["valid_in_train_exact"])
    m("nSpeakers", comma(s["n_speakers"])); m("nSingleSpeakers", comma(s["speakers_with_1_stmt"]))
    m("topTenShare", pct(s["share_rows_top10_speakers"])); m("testSeenSpeaker", pct(s["test_rows_seen_speaker_pct"]))
    own = s["own_label_count_ge1_pct_by_split"]
    m("ownLabelMin", pct(min(own.values()))); m("ownLabelMax", pct(max(own.values())))
    other = s["pct_rows_other_label_count_ge1"].values()
    m("otherLabelMin", pct(min(other))); m("otherLabelMax", pct(max(other)))
    m("singleExact", pct(s["single_stmt_history_equals_own_label_pct"]))
    m("nSingleChecked", comma(s["single_stmt_speakers_checked"]))
    m("allZeroPct", pct(s["rows_history_all_zero_pct"]))
    df = pd.concat([load_split(p) for p in ["train", "valid", "test"]], ignore_index=True)
    zero = df[(df[COUNT_COLS] == 0).all(axis=1)]
    m("allZeroTrue", pct(100 * (zero.label == "true").mean()))

    # label table: official counts + disjoint test share
    d = s["label_dist"]
    rows = [f"{l} & {comma(d['train'][l])} & {comma(d['valid'][l])} & {comma(d['test'][l])} & "
            f"{pct(s['label_pct_train'][l])} & {pct(s['disjoint_test_label_pct'][l])}{NL}" for l in LABELS]
    total = f"Total & {comma(s['sizes']['train'])} & {comma(s['sizes']['valid'])} & {comma(s['sizes']['test'])} & &{NL}"
    write_table("labels", "lrrrrr", [f"Label & Train & Valid & Test & Train \\% & Disj.\\ test \\%{NL}"], rows,
                ["\\midrule", total],
                md_cols=["Label", "Train", "Valid", "Test", "Train %", "Disjoint test %"])
    off_te = pd.Series(d["test"]) / sum(d["test"].values()) * 100
    m("disjLabelGap", pct(max(abs(off_te[l] - s["disjoint_test_label_pct"][l]) for l in LABELS)))

    # disjoint test speakers and party mix
    tr_off, _, te_off = load_splits("official")
    te_dis = load_splits("disjoint")[2]
    m("disjTestSpeakers", te_dis.speaker.nunique()); m("disjTestTopSpeaker", te_dis.speaker.value_counts().iloc[0])
    m("repShareOff", pct(100 * (te_off.party == "republican").mean()))
    m("repShareDisj", pct(100 * (te_dis.party == "republican").mean()))
    # macro-F1 of always predicting the most common training label
    p = (te_off.label == tr_off.label.value_counts().idxmax()).mean()
    m("majorityFone", f3(2 * p / (1 + p) / len(LABELS)))


def leak():
    k = json.loads((R / "leak_check.json").read_text())
    m("histEqualsDataset", pct(k["history_equals_dataset_label_counts_pct_speakers"]))
    m("histFromOutside", k["history_counts_from_outside_dataset"])
    m("histConstant", pct(100 * k["history_constant_within_speaker"]))
    m("lookupResolved", pct(100 * k["official"]["resolved_frac"]))
    m("lookupResolvedAcc", pct(100 * k["official"]["acc_on_resolved"]))
    off, nn, cl = k["official"], k["no_name"]["official"], k["clean"]["official"]
    m("lookupName", f3(off["macro_f1"]))
    m("lookupNoName", f3(nn["history+party/job/state"]["macro_f1"]))
    m("lookupHist", f3(nn["history only"]["macro_f1"]))
    clean_vals = [k["clean"][s][key]["macro_f1"] for s in ["official", "disjoint"]
                  for key in ["speaker name", "history+party/job/state", "history only"] if key in k["clean"][s]]
    m("lookupCleanMin", f"{min(clean_vals):.2f}"); m("lookupCleanMax", f"{max(clean_vals):.2f}")
    rows = []
    for label, key in [("Speaker name", None), ("History + party/job/state", "history+party/job/state"),
                       ("History only", "history only")]:
        old = off["macro_f1"] if key is None else nn[key]["macro_f1"]
        rows.append(f"{label} & {f3(old)} & {f3(cl[key or 'speaker name']['macro_f1'])}{NL}")
    write_table("leak", "lcc", [f"Lookup key & Corrected history & Clean history{NL}"], rows,
                md_cols=["Lookup key", "Corrected history", "Clean history"])


def lr():
    runs = pd.read_csv(R / "runs.csv")
    runs = runs[runs.model == "lr"]

    def get(split, inp, hist, dropped="none"):
        return runs[(runs.split == split) & (runs.input == inp) & (runs.history == hist)
                    & (runs.dropped == dropped)].iloc[0]

    conds = [("Text only", "text", "none", "none", "Text"),
             ("Text + meta, raw history", "text+meta", "raw", "none", "Raw"),
             ("Text + meta, corrected", "text+meta", "corrected", "none", "Corr"),
             ("Text + meta, clean", "text+meta", "clean", "none", "Clean"),
             ("Text + meta, no history", "text+meta", "none", "history", "NoHist")]
    rows = []
    for label, inp, hist, dropped, tag in conds:
        cells = []
        for split, s in SPLITS:
            r = get(split, inp, hist, dropped)
            m(f"lr{tag}{s}", f3(r.macro_f1))
            m(f"lr{tag}{s}Bin", f3(r.binary_macro_f1))
            cells += [f3(r.macro_f1), f3(r.accuracy), f3(r.binary_macro_f1)]
        rows.append(f"{label} & " + " & ".join(cells) + NL)
    write_table("lr", "lcccccc",
                [f" & \\multicolumn{{3}}{{c}}{{Official split}} & \\multicolumn{{3}}{{c}}{{Speaker-disjoint split}}{NL}",
                 "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
                 f"Condition & Macro-F1 & Accuracy & Binary F1 & Macro-F1 & Accuracy & Binary F1{NL}"], rows,
                md_cols=["Condition", "Official macro-F1", "Official accuracy", "Official binary F1",
                         "Disjoint macro-F1", "Disjoint accuracy", "Disjoint binary F1"])
    m("lrRawGain", f3(get("official", "text+meta", "raw").macro_f1 - get("official", "text", "none").macro_f1))

    abl = pd.read_csv(R / "ablation_lr.csv")
    full = [f3(abl[(abl.split == sp) & (abl.dropped == "none")].macro_f1.item()) for sp, _ in SPLITS]
    rows = [f"none (all fields) & {full[0]} & & {full[1]} &{NL}"]
    for f in [f for f in abl.dropped.unique() if f != "none"]:
        cells = []
        for split, _ in SPLITS:
            r = abl[(abl.split == split) & (abl.dropped == f)].iloc[0]
            cells += [f3(r.macro_f1), signed(r.change)]
        rows.append(f"$-${f} & " + " & ".join(cells) + NL)
    write_table("ablation", "lcccc",
                [f" & \\multicolumn{{2}}{{c}}{{Official}} & \\multicolumn{{2}}{{c}}{{Disjoint}}{NL}",
                 "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}", f"Removed & Macro-F1 & Change & Macro-F1 & Change{NL}"],
                rows, md_cols=["Removed", "Official macro-F1", "Change", "Disjoint macro-F1", "Change"])
    m("ablMaxChange", f3(abl.change.abs().max()))


def roberta(model="roberta-base", prefix="rb"):
    """Seed means for a RoBERTa model at its chosen learning rate (same rule as summarize_results)."""
    runs = [json.loads(f.read_text()) for f in (R / "transformers").glob(f"{model}_*.json")]
    runs = [r for r in runs if r["args"]["task"] == "6way" and not r["args"]["drop"]
            and not r["args"].get("raw_credit") and r["val_macro_f1"] >= 0.10]
    lr = max([r for r in runs if r["args"]["meta"] == "none" and r["args"]["split"] == "official"],
             key=lambda r: r["val_macro_f1"])["args"]["lr"]
    for split, s in SPLITS:
        for tag, meta, clean in [("Text", "none", False), ("Corr", "all", False), ("Clean", "all", True)]:
            fs = [r["macro_f1"] for r in runs if r["args"]["lr"] == lr and r["args"]["split"] == split
                  and r["args"]["meta"] == meta and bool(r["args"].get("clean_credit")) == clean]
            m(f"{prefix}{tag}{s}", f3(statistics.mean(fs)) if fs else "\\todo{n/a}")


def bias():
    b, g = pd.read_csv(R / "bias.csv"), pd.read_csv(R / "bias_gap.csv")
    for split, s in SPLITS:
        for party, p in [("republican", "Rep"), ("democrat", "Dem")]:
            r = b[(b.split == split) & (b.party == party)].iloc[0]
            m(f"falseShare{p}{s}", pct(100 * r.false_share))
            m(f"n{p}{s}", comma(r.n))
    name = {"lr": "LR", "roberta-base": "RoBERTa-base", "roberta-large": "RoBERTa-large"}
    tag = {"lr": "lr", "roberta-base": "rb", "roberta-large": "rl"}
    conds = [("text", "none", "text", "Text"), ("text+meta", "clean", "+ meta (clean)", "Meta"),
             ("text+meta", "raw", "+ meta (raw)", "Raw")]

    def star(row):
        return "*" if row.ci_low > 0 or row.ci_high < 0 else ""

    rows = []
    for model in [x for x in name if x in set(b.model)]:
        for inp, hist, label, t in conds:
            sel = b[(b.model == model) & (b.input == inp) & (b.history == hist)]
            if sel.empty:
                continue
            cells = []
            for split, s in SPLITS:
                pr = sel[sel.split == split].set_index("party")
                gg = g[(g.model == model) & (g.input == inp) & (g.history == hist)
                       & (g.split == split)].set_index("metric")
                ff, ms = gg.loc["false_flag"], gg.loc["miss"]
                key = f"{tag[model]}{t}{s}"
                m(f"ffRep{key}", f3(pr.loc["republican", "false_flag"]))
                m(f"ffDem{key}", f3(pr.loc["democrat", "false_flag"]))
                m(f"missRep{key}", f3(pr.loc["republican", "miss"]))
                m(f"missDem{key}", f3(pr.loc["democrat", "miss"]))
                m(f"ffGap{key}", signed(ff.gap_r_minus_d))
                m(f"ffGapCI{key}", f"[{signed(ff.ci_low)}, {signed(ff.ci_high)}]")
                m(f"missGap{key}", signed(ms.gap_r_minus_d))
                cells += [f3(pr.loc["republican", "false_flag"]), f3(pr.loc["democrat", "false_flag"]),
                          signed(ff.gap_r_minus_d) + star(ff), signed(ms.gap_r_minus_d) + star(ms)]
            rows.append(f"{name[model]} & {label} & " + " & ".join(cells) + NL)
    write_table("bias", "llcccccccc",
                [f" & & \\multicolumn{{4}}{{c}}{{Official split}} & \\multicolumn{{4}}{{c}}{{Speaker-disjoint split}}{NL}",
                 "\\cmidrule(lr){3-6}\\cmidrule(lr){7-10}",
                 f"Model & Input & FF (R) & FF (D) & FF gap & Miss gap & FF (R) & FF (D) & FF gap & Miss gap{NL}"],
                rows, md_cols=["Model", "Input", "Official FF (R)", "Official FF (D)", "Official FF gap",
                               "Official miss gap", "Disjoint FF (R)", "Disjoint FF (D)", "Disjoint FF gap",
                               "Disjoint miss gap"])


CITES = {"wang2017liar": "Wang, 2017", "long2017speaker": "Long et al., 2017",
         "kirilin2018credibility": "Kirilin and Strube, 2018", "alhindi2018evidence": "Alhindi et al., 2018",
         "mifsud2021trust": "Mifsud et al., 2021", "devlin2019bert": "Devlin et al., 2019",
         "liu2019roberta": "Liu et al., 2019", "guo2022survey": "Guo et al., 2022",
         "pelrine2021simple": "Pelrine et al., 2021", "lee2020lmfact": "Lee et al., 2020",
         "buchholz2023gpt3": "Buchholz, 2023", "pelrine2023gpt4": "Pelrine et al., 2023",
         "hu2024badactor": "Hu et al., 2024", "geirhos2020shortcut": "Geirhos et al., 2020",
         "zhou2024shortcut": "Zhou et al., 2024", "kaufman2012leakage": "Kaufman et al., 2012"}


def cite_md(keys):
    return "(" + "; ".join(CITES.get(k.strip(), k.strip()) for k in keys.split(",")) + ")"


def braced(s, i):
    """Content of the {...} group starting at s[i] == '{', and the index after it."""
    depth, j = 0, i
    while True:
        depth += {"{": 1, "}": -1}.get(s[j], 0)
        if depth == 0:
            return s[i + 1:j], j + 1
        j += 1


def tex_to_md(s, refs=None):
    """The small LaTeX subset used in om_sections.tex -> Markdown."""
    refs = refs or {}
    s = re.sub(r"\\([A-Za-z]+)(\{\})?", lambda g: str(MACROS.get(g[1], g[0])), s)  # numbers
    s = re.sub(r"\\todo\{([^}]*)\}", r"**[TODO: \1]**", s)
    s = re.sub(r"\\textbf\{([^}]*)\}", r"**\1**", s)
    s = re.sub(r"\\(?:emph|textit)\{([^}]*)\}", r"*\1*", s)
    s = re.sub(r"\\texttt\{((?:\\[{}]|[^{}])*)\}", r"`\1`", s)
    s = re.sub(r"~?\\cite\{([^}]*)\}", lambda g: " " + cite_md(g[1]), s)
    s = re.sub(r"(Table|Section|Figure)~\\ref\{([^}]*)\}", lambda g: refs.get(g[2], g[0]), s)
    for a, b in [("\\%", "%"), ("``", '"'), ("''", '"'), ("--", "-"), ("\\in", "in"), ("\\{", "{"),
                 ("\\}", "}"), ("\\log", "log"), ("\\_", "_"),
                 ("\\sum_{j : s_j = s}", "sum over j with s_j = s of"), ("$", ""), ("\\ ", " "), ("~", " ")]:
        s = s.replace(a, b)
    return s


def write_markdown():
    """report/om_sections.md: a readable copy of om_sections.tex with the same numbers."""
    tex = "\n".join(l for l in (REPORT / "om_sections.tex").read_text().splitlines() if not l.startswith("%"))
    envs = list(re.finditer(r"\\begin\{(table\*?|figure\*?)\}.*?\\end\{\1\}", tex, flags=re.S))
    refs, n_tab, n_fig = {}, 0, 0
    for e in envs:  # number tables and figures in order
        label = re.search(r"\\label\{([^}]*)\}", e[0])[1]
        if e[1].startswith("table"):
            n_tab += 1; refs[label] = f"Table {n_tab}"
        else:
            n_fig += 1; refs[label] = f"Figure {n_fig}"
    for g in re.finditer(r"\\(?:sub)*section\{([^}]*)\}\s*\\label\{([^}]*)\}", tex):
        refs[g[2]] = f'the "{g[1]}" section'

    def prose(s):
        s = re.sub(r"\\label\{[^}]*\}\n?", "", s)
        s = re.sub(r"\\\[(.*?)\\\]", r"\n\n    \1\n\n", s, flags=re.S)  # display math as an indented line
        for cmd, hashes in [("subsubsection", "####"), ("subsection", "###"), ("section", "##")]:
            s = re.sub(r"\\" + cmd + r"\{([^}]*)\}", hashes + r" \1", s)
        return tex_to_md(s, refs)

    out, pos = [], 0
    for e in envs:
        out.append(prose(tex[pos:e.start()])); pos = e.end()
        body = e[0]
        i = body.index("\\caption{") + len("\\caption")
        caption = tex_to_md(braced(body, i)[0].replace("*", "\\*"), refs)
        name = refs[re.search(r"\\label\{([^}]*)\}", body)[1]]
        if e[1].startswith("table"):
            table = TABLE_MD[re.search(r"\\input\{tables/([^}]*)\}", body)[1]]
            out.append(f"\n**{name}.** {caption}\n\n{table}\n")
        else:
            img = re.search(r"\\includegraphics(\[[^]]*\])?\{([^}]*)\}", body)[2].replace(".pdf", ".png")
            out.append(f"\n![{name}]({img})\n\n**{name}.** {caption}\n")
    out.append(prose(tex[pos:]))
    related = "\n".join(l for l in (REPORT / "om_related_work.tex").read_text(encoding="utf-8").splitlines()
                        if not l.startswith("%"))
    related = re.sub(r"\\label\{[^}]*\}\n?", "", re.sub(r"\\subsection\{([^}]*)\}", r"### \1", related))
    md = tex_to_md(related, refs) + "\n\n" + "".join(out)
    head = ("# Om's report sections (readable copy)\n\n"
            "Same text and numbers as `om_related_work.tex` and `om_sections.tex`, which go into the LaTeX report. "
            "Generated by `src/report_numbers.py`: edit the .tex, then rerun it.\n\n")
    (REPORT / "om_sections.md").write_text(head + re.sub(r"\n{3,}", "\n\n", md).strip() + "\n", encoding="utf-8")


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    dataset(); leak(); lr(); roberta(); roberta("roberta-large", "rl"); bias()
    write_markdown()
    lines = ["% Generated by src/report_numbers.py from results/. Do not edit by hand.",
             "\\providecommand{\\todo}[1]{\\textcolor{red}{[#1]}}"]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in MACROS.items()]
    (REPORT / "numbers.tex").write_text("\n".join(lines) + "\n")
    print(f"wrote {REPORT / 'numbers.tex'} ({len(MACROS)} numbers) and {len(list(TABLES.glob('*.tex')))} tables")


if __name__ == "__main__":
    main()
