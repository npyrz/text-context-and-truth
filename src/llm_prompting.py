"""Run zero- or six-shot LIAR evaluations through an OpenAI-compatible endpoint.

Set LLM_BASE_URL and LLM_API_KEY for your provider. For local Ollama, use
http://127.0.0.1:11434/v1 and the placeholder key ollama.

    python src/llm_prompting.py --model qwen3:0.6b --no-thinking --grid --smoke
    python src/llm_prompting.py --model qwen3:0.6b --no-thinking --grid
    python src/llm_prompting.py --model my-model --split disjoint --shots 6 --meta all

The smoke test uses 20 validation statements per split. Limited test runs and
smoke tests are scored separately from full runs.
"""
import argparse
from contextlib import closing
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
import re
import sqlite3

from openai import OpenAI

from data import LABELS, load_splits
from evaluate import UNPARSEABLE, evaluate, run_name
from metadata import text_only, text_with_meta

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
SPLITS = ("official", "disjoint")
SAMPLE_SEED = 412
SYSTEM = (
    "Rate the truthfulness of the political statement using exactly one PolitiFact label: "
    "pants-fire, false, barely-true, half-true, mostly-true, or true. "
    "Answer with the label only."
)
LABEL_REPLY = re.compile(
    r"""[\s*_\x60"']*(?:(?:label|answer|rating)\s*[:=]\s*)?[\s*_\x60"']*"""
    r"(pants(?:[ -]+on)?[ -]+fire|barely[ -]+true|half[ -]+true|mostly[ -]+true|false|true)"
    r"""[\s*_\x60"'.!]*"""
)


def parse(text):
    cleaned = text.casefold().translate(str.maketrans("‐‑–—", "----"))
    match = LABEL_REPLY.fullmatch(cleaned)
    if not match:
        return UNPARSEABLE
    label = "-".join(re.split(r"[ -]+", match[1]))
    return "pants-fire" if label == "pants-on-fire" else label


def fewshot_rows(train, split, path):
    saved = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if split not in saved:
        ordered = train.sort_values("id")
        saved[split] = [
            ordered.loc[ordered["label"] == label, "id"].sample(1, random_state=SAMPLE_SEED).item()
            for label in LABELS
        ]
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(saved, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)
    rows = train.set_index("id").loc[saved[split]]
    if rows["label"].tolist() != LABELS:
        raise ValueError(f"{path} must specify one training example per label in label order")
    return rows


def cached_reply(cache, client, options, messages, split, shots, meta, statement_id):
    request = json.dumps(
        [str(client.base_url), options, messages, split, shots, meta, statement_id],
        sort_keys=True, ensure_ascii=False,
    )
    key = sha256(request.encode("utf-8")).hexdigest()
    row = cache.execute("SELECT reply FROM replies WHERE key = ?", (key,)).fetchone()
    if row is not None:
        return row[0]
    response = client.chat.completions.create(messages=messages, **options)
    reply = response.choices[0].message.content or ""
    with cache:
        cache.execute("INSERT OR IGNORE INTO replies VALUES (?, ?)", (key, reply))
    return reply


def run_setting(cache, client, options, model_name, rows, examples, split, shots, meta, results, summaries):
    def prompt(row):
        statement = text_with_meta(row, history="clean") if meta == "all" else f"Statement: {text_only(row)}"
        return f"{statement}\nLabel:"

    messages = [{"role": "system", "content": SYSTEM}]
    if shots:
        for example in examples.itertuples():
            messages.extend([
                {"role": "user", "content": prompt(example)},
                {"role": "assistant", "content": example.label},
            ])
    info = {
        "model": model_name, "input": "text+meta" if meta == "all" else "text",
        "history": "clean" if meta == "all" else "none", "dropped": "none",
        "split": split, "shots": shots, "seed": 0,
    }
    name = run_name(info)
    print(f"Starting {name} ({len(rows)} statements)", flush=True)
    predictions = []
    for i, row in enumerate(rows.itertuples(), start=1):
        chat = [*messages, {"role": "user", "content": prompt(row)}]
        reply = cached_reply(cache, client, options, chat, split, shots, meta, row.id)
        predictions.append(parse(reply))
        if i % 100 == 0:
            print(f"{name}: {i}/{len(rows)}", flush=True)

    metrics = evaluate(info, rows["id"], rows["label"], predictions, results=results)
    unparsed = predictions.count(UNPARSEABLE)
    summary = {**metrics, "provider_model": options["model"], "temperature": options["temperature"],
               "n": len(rows), "unparsed": unparsed}
    (summaries / f"{name}.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"{name}: {len(rows) - unparsed}/{len(rows)} replies parsed", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--split", choices=SPLITS, default="official")
    ap.add_argument("--shots", type=int, choices=(0, 6), default=0)
    ap.add_argument("--meta", choices=("none", "all"), default="none")
    ap.add_argument("--grid", action="store_true", help="run all eight split, shot and input combinations")
    ap.add_argument("--no-thinking", action="store_true", help="send reasoning_effort=none to compatible endpoints")
    sample = ap.add_mutually_exclusive_group()
    sample.add_argument("--limit", type=int, help="score a fixed-size sample from each selected test set")
    sample.add_argument("--smoke", action="store_true", help="score 20 validation rows per selected split")
    args = ap.parse_args()
    if args.limit is not None and args.limit < 0:
        ap.error("--limit cannot be negative")

    out_dir = RESULTS / "llm"
    results = RESULTS
    if args.smoke:
        results = out_dir / "smoke"
    elif args.limit:
        results = out_dir / "smoke" / f"test-{args.limit}"
    summaries = out_dir if results == RESULTS else results
    summaries.mkdir(parents=True, exist_ok=True)

    model_name = "llm-" + re.sub(r"[^a-zA-Z0-9.-]+", "-", args.model).strip(".-").lower()
    cache_path = out_dir / f"cache_{model_name}.sqlite3"
    options = {"model": args.model, "temperature": 0, "max_tokens": 16}
    if args.no_thinking:
        options["extra_body"] = {"reasoning_effort": "none"}
    splits = SPLITS if args.grid else (args.split,)
    settings = list(product((0, 6), ("none", "all"))) if args.grid else [(args.shots, args.meta)]

    with OpenAI(base_url=os.getenv("LLM_BASE_URL"), api_key=os.getenv("LLM_API_KEY"), timeout=90,
                max_retries=3) as client, closing(sqlite3.connect(cache_path)) as cache:
        cache.execute("CREATE TABLE IF NOT EXISTS replies (key TEXT PRIMARY KEY, reply TEXT NOT NULL)")
        for split in splits:
            train, valid, test = load_splits(split)
            examples = None
            if args.grid or args.shots == 6:
                examples = fewshot_rows(train, split, RESULTS / "llm_fewshot_ids.json")
            rows = valid if args.smoke else test
            limit = 20 if args.smoke else args.limit
            if limit:
                rows = rows.sample(min(limit, len(rows)), random_state=SAMPLE_SEED)
            for shots, meta in settings:
                run_setting(cache, client, options, model_name, rows, examples, split, shots, meta, results, summaries)


if __name__ == "__main__":
    main()
