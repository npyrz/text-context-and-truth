# Text, Context, and Truth

**University of Illinois Chicago · CS 412 team project · Fall 2026**

Does knowing who made a political claim help a model classify it? We compared logistic regression, BERT, RoBERTa and prompted language models on the six truthfulness labels in the [LIAR dataset](data/README.md). We tested both the original split and a second split where every test speaker was new to the model.

## What we found

**The original speaker counts gave away part of the answer.** They included the label of the claim being scored. With those counts, logistic regression appeared to improve from **0.253 to 0.438** macro-F1. When we rebuilt the counts using only training labels, its score returned to **0.252**.

| Model and input | Original test split | Unseen speakers |
| --- | ---: | ---: |
| Logistic regression · text | 0.253 | 0.231 |
| Logistic regression · text and clean metadata | 0.252 | 0.224 |
| RoBERTa-base · text | 0.287 | 0.281 |
| RoBERTa-base · text and clean metadata | 0.291 | 0.265 |
| RoBERTa-large · text | 0.282 | 0.287 |
| RoBERTa-large · text and clean metadata | 0.295 | 0.270 |

Scores are six-class macro-F1, which weights all six labels equally. RoBERTa scores average three training seeds. On unseen speakers, all three models scored lower with metadata. Our [paired bootstrap analysis](results/paired_bootstrap.csv) compared the effect of adding metadata with the effect of increasing model size across 1,000 resamples per split.

[Model comparisons](results/model_comparison.csv) · [All runs, including raw counts](results/runs.csv) · [Confusion matrices](report/figures/confusion_matrices.png) · [Prompting experiments](results/chat_subset/comparison.csv)

## Team contributions

- **Noah** ran the zero-shot and few-shot experiments with Qwen3 and Granite, compared Claude and GPT on the same sample of claims, and prepared the combined results, paired bootstrap analysis and diagnostic figures.
- **Om** built the data pipeline, corrected the label leakage, trained the logistic regression baseline, analyzed errors by party and ran the RoBERTa-large reruns.
- **Yusif** trained RoBERTa-base, produced the clean metadata runs and set up the RoBERTa-large reruns.

## Reproduce the analysis

The [saved results](results/) can be inspected directly. To rerun the experiments, follow the [dataset setup](data/README.md), then run these commands in a Python virtual environment from the repository root.

```sh
python -m pip install -r requirements.txt
python -m pytest tests
python src/score_chat_subset.py
```

The last command recomputes the exploratory chat comparison from saved predictions. The full transformer runs require substantially more compute.

<details>
<summary><strong>Leakage checks, model comparisons and error analysis</strong></summary>

These findings use six-class test macro-F1 and seed 412 unless a mean over seeds is given.

1. **Raw credit history leaks the label.** LIAR's credit counts include the statement being classified. Logistic regression (final runs, `results/runs.csv`) goes from 0.253 (text) to 0.438 with raw metadata, but scores 0.252 once `data.correct_credit()` removes the row's own label, so the whole gain is leakage.
2. **The correction is not enough for models that can memorize speakers.** The counts are one snapshot per speaker, so the corrected history is `speaker_total - onehot(label)`. Training labels reveal each speaker's total. A lookup with no learning (`src/leak_check.py`) uses this to label 83.6% of official test rows at 99.7% accuracy, for 0.872 macro-F1 overall. Leaving the speaker name out doesn't help: history plus party/job/state still labels 80.7% of rows (0.847 macro-F1), and history alone 57.0% (0.686). LR can't do this lookup. Transformers seem to partly learn it: RoBERTa-large with *corrected* credit scores 0.503, above its raw-credit run (0.481). On the speaker-disjoint split the lookup finds nothing.
   **Fix:** the counts turn out to be the speaker's labels summed over all of LIAR, test set included (96.9% of speakers match exactly, and no count comes from outside the dataset), so no subtraction can clean them. `data.add_clean_history()` rebuilds the history from training labels only (`history="clean"` in `metadata.py`, `--clean-credit` in `finetune_transformer.py`). On the clean history the same lookups fall to chance (macro-F1 0.06-0.10), and its columns don't change when test labels are shuffled. Metadata runs from now on should use it.
3. **With leak-free history, metadata adds nothing to LR.** Final LR runs (`results/runs.csv`): text 0.253, text + metadata with clean history 0.252 on the official split; 0.231 vs 0.224 on the disjoint split. Raw history gives 0.438 / 0.411, all leak. Every single-field ablation stays within 0.013, which is noise.
4. **Transformers beat TF-IDF on text alone, but model size doesn't help.** Text-only: LR 0.253, BERT-base 0.286, RoBERTa-base 0.284, BERT-large 0.283. RoBERTa-large (3 seeds): 0.282 ± 0.008 official, 0.287 ± 0.007 disjoint, vs 0.287 ± 0.004 and 0.281 ± 0.013 for RoBERTa-base. Binary: 0.631 to 0.640 for every model.
5. **For unseen speakers, honest metadata adds nothing.** On the speaker-disjoint split, corrected metadata gives LR 0.219 vs 0.231 for text, and RoBERTa-base 0.265 ± 0.031 vs 0.281 ± 0.013 for text (mean ± SD over 3 seeds). On the official split the same RoBERTa-base comparison is 0.369 ± 0.013 vs 0.287 ± 0.004, and that gap is the leak. Raw credit still "helps" on the disjoint split (LR 0.411, RoBERTa-base 0.431) only because it contains the label.
6. **Clean metadata doesn't raise accuracy, but it shifts errors by party.** Text-only models flag true-leaning statements as false-leaning at similar rates for both parties (Republican minus Democrat gap, official split: LR +0.025, RoBERTa-base +0.070). With clean metadata the gap grows to +0.286 (LR) and +0.234 (RoBERTa-base), and false Democratic statements are missed more often. RoBERTa-large shows a gap already on text (+0.111) that grows to +0.202 with clean metadata, while its macro-F1 barely moves (0.282 to 0.295 official, 0.287 to 0.270 disjoint). The gap stays on the disjoint split (RoBERTa-base +0.184, RoBERTa-large +0.113), so it comes from party-level cues, not speaker memorization. Base rates differ: 45.9% of Republican test statements are false-leaning vs 32.7% of Democratic ones. Numbers in `results/bias.csv` and `results/bias_gap.csv` (95% bootstrap intervals).
7. **Leave-one-field-out results for RoBERTa-base are unstable.** Rerunning seed 412 with a different batch setup moved the full model from 0.315 to 0.381 and single ablations by up to 0.09. They aren't usable on the official split while history leaks. Only dropping credit brings it back to text level (0.295).

## Final analysis assets

- `results/runs.csv` contains per-run scores. `results/predictions/` contains the statement IDs, true labels, and predictions.
- `report/tables/models_official.tex` and `report/tables/models_disjoint.tex` compare text and clean metadata. The tables report sample standard deviations for the three-seed RoBERTa conditions. Binary macro-F1 groups predictions from the six-class models.
- `report/tables/paired_bootstrap.tex` reports differences in six-class macro-F1 and 95% confidence intervals. For metadata gain minus scale gain, the estimate is +0.009 on the official split (95% CI −0.012 to +0.031) and −0.022 on the speaker-disjoint split (95% CI −0.041 to −0.002).
- `report/figures/` contains the confusion matrices, per-label precision and recall, clean LR ablation, and party-bias figures. The first two figures use the highest-scoring official text and clean-metadata conditions by mean macro-F1 and show the seed closest to each mean. The clean field ablation covers logistic regression. Earlier RoBERTa field ablations used the older credit-history correction.

## Exploratory web chat comparison

Claude Sonnet 5.5 and GPT-6.2 Sol were run at Medium effort through their chat interfaces. Each model saw six training examples per split and classified the same 60 test claims with each input setting (text only or clean metadata). Each test sample contains 10 claims per label and was selected with seed 412. The chat runs used a single batch of 60 claims and the interfaces controlled sampling settings. The matched Qwen3 and Granite references use their saved one-claim-per-request predictions on those same items.

- [Compare six-shot scores and metadata changes](results/chat_subset/comparison.csv).
- [Review individual run scores](results/chat_subset/runs.csv) and [statement-level chat predictions](results/chat_subset/predictions/).
- [Find the test IDs and labels](results/chat_subset/items.csv) and the [chat prompt](results/chat_subset/prompt.txt). The six fixed demonstrations for each split are listed in [the training example IDs](results/llm_fewshot_ids.json).

Recompute these scores with `python src/score_chat_subset.py` from the repository root.

</details>

<details>
<summary><strong>Repository layout and full experiment commands</strong></summary>

## Layout
- `data/raw/` LIAR TSVs go here (not committed, see `data/README.md` for source and MD5s)
- `data/splits/` speaker-disjoint split as TSVs (committed)
- `src/data.py` loading with our column names, `_corr` columns, `load_splits("official"|"disjoint")` (adds the leak-free `_clean` history)
- `src/metadata.py` the shared metadata line: `text_with_meta(row, fields, history)`
- `src/evaluate.py` shared scoring: `evaluate(run_info, ids, y_true, y_pred)` -> `results/runs.csv`, `results/predictions/<run_name>.csv`
- `src/make_splits.py` writes `data/splits/`
- `tests/` tests for the scoring code and the clean history (`python -m pytest tests`)
- `src/analyze_data.py` dataset stats -> `results/eda.txt`, `results/data_stats.json`, `results/label_dist.{pdf,png}`
- `src/baseline_lr.py` final LR runs (text, + meta with raw / corrected / clean history, ablations) -> `results/runs.csv`, `results/predictions/`, `results/ablation_lr.csv` (about 2 min on CPU)
- `src/baseline_lr_v1.py` the intermediate-report LR grid -> `results/lr_results.json`
- `src/finetune_transformer.py` one BERT/RoBERTa run -> `results/transformers/<run>.json` (val history and test predictions included)
- `src/export_transformers.py` adds every transformer run (chosen LR, 6-way) to `results/runs.csv` and `results/predictions/` through `evaluate.py`, so tables can be built from `runs.csv` alone
- `src/run_grid.py` the full transformer grid, skips finished runs. Base models first, then large
- `src/leak_check.py` residual credit-history leak test -> `results/leak_check.json`
- `src/summarize_results.py` builds `results/RESULTS.md` from all result JSONs
- `src/bias.py` per-party false-flag rate, miss rate and macro-F1 -> `results/bias.csv`, `results/bias_gap.csv`, `report/figures/bias.{pdf,png}`
- `src/report_numbers.py` writes every number in `report/om_sections.tex` to `report/numbers.tex` and `report/tables/` from `results/`, plus `report/om_sections.md`, a readable copy of those sections and of `report/om_related_work.tex`
- `report/references.bib` the bibliography for the report. `report/figures/*.png` are PNG copies of the PDF figures, for slides
- `src/llm_prompting.py` zero/few-shot LLM eval through any OpenAI-compatible API
- `notebooks/run_transformers_colab.ipynb` the grid on a free Colab T4
- `notebooks/run_large_kaggle.ipynb` RoBERTa-large text-only reruns on a Kaggle T4 (one GPU, retries at lr 5e-6 if a run collapses)
- `tools/train_gpu.bat` Windows setup (CUDA PyTorch in `.venv`) plus the grid on a local NVIDIA GPU. `tools/check_gpu.bat` prints GPU/driver info
- `results/transformer_grid_log.txt` timing and status of every grid run
- `docs/project_proposal.pdf` the proposal

Run names read `<model>_<meta>[-<dropped field>][_rawcredit|_cleancredit]_<split>_<task>_lr<lr>_s<seed>`.

## Run

For the prompting commands, set `MODEL_ID`, `LLM_BASE_URL` and `LLM_API_KEY` in your environment first.

```sh
pip install -r requirements.txt
cd src
python data.py                      # label counts per file: checks the data loads
python analyze_data.py
python make_splits.py
python baseline_lr.py
python run_grid.py                  # GPU; or one run: python finetune_transformer.py --model roberta-base --meta all
python export_transformers.py        # after new transformer runs
python leak_check.py
python summarize_results.py
python bias.py                      # after new prediction files land
python report_numbers.py            # then recompile report/om_sections.tex
python llm_prompting.py --model "$MODEL_ID" --grid --smoke
python llm_prompting.py --model "$MODEL_ID" --grid
python prepare_results.py
```

The LLM smoke test uses 20 validation statements per split and writes its results separately. The full grid saves one row per setting in `results/runs.csv` with statement-level predictions. Rerun the same command to resume from cached replies. For an additional LLM, use the same grid and saved examples in `results/llm_fewshot_ids.json`. Set `LLM_BASE_URL` to the endpoint and `LLM_API_KEY` to its API key. For local Ollama, use `http://127.0.0.1:11434/v1` and the placeholder key `ollama`; pass `--no-thinking` for Qwen3. For hosted runs, use `https://api.anthropic.com/v1/` for Claude or `https://api.openai.com/v1` for OpenAI and pass an exact model ID that supports chat completions and temperature 0. Save the provider model ID with the results. `python prepare_results.py` incorporates additional LLM runs into the shared tables.

Local runs used Ollama `qwen3:1.7b` (8f68893c685c) and `granite4:micro` (89962fcc7523, Q4_K_M). Both used one statement per request at temperature 0 with a 16-token output limit.

Transformer setup: 4 epochs, effective batch 32 (large: 16), max length 160, 10% warmup, weight decay 0.01, best epoch by validation macro-F1. Seed 412 for the LR grid, leak demo and ablations; seeds 412–414 for the main RoBERTa text and clean-history comparisons. Base models use fp16, large models bf16 (only on GPUs with native bf16). Base model LR picked from {1e-5, 2e-5, 3e-5} on validation; large models use 1e-5. The grid ran on an RTX 4060 laptop GPU (8 GB) on Nov 1-2, 2026, about 4 min per base run and 15 min per large run. RoBERTa-base seeds 413/414 and the seed-412 reruns of its metadata, ablation and disjoint runs (Nov 25) used micro-batch 16 with 2 accumulation steps, so the same effective batch of 32; so did the RoBERTa-base clean-history runs (Nov 28). The RoBERTa-large text-only and clean-history runs (Nov 28, seeds 412-414) used micro-batch 8 with 2 accumulation steps (effective 16) in bf16. The old seed-412 files, including the collapsed fp16 RoBERTa-large text-only run, are kept in `results/transformers/om_setup/`.

Metadata is serialized as text before the statement. The shared line (`src/metadata.py`, `--meta-format v2`), is available for further experiments.
`party: democrat | job: state delegate | state: virginia | context: a floor speech. | history: barely-true 0, false 0, half-true 0, mostly-true 1, pants-fire 0 || statement: <statement>`

All transformer runs, including the clean-history runs, used the older line (`--meta-format v1`, still the default so reruns match):
`speaker: scott surovell | party: democrat | job: State delegate | state: Virginia | context: a floor speech. | subject: energy, history, job-accomplishments | history: pants-fire 0, false 0, barely-true 0, half-true 0, mostly-true 1 || <statement>`

</details>
