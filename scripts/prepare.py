"""Download pinned snapshots and prepare a small Spider validation subset."""
import argparse
import hashlib
import json
import re
import zipfile
from pathlib import Path

from datasets import Dataset, load_dataset
from huggingface_hub import HfApi, snapshot_download

from spider_trace.limits import PROMPT_TOKENS
from spider_trace.prompts import build_messages, tool_bindings
from spider_trace.provenance import sha256
from spider_trace.sql import execute_query, find_validation_database_root



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--db-id", help="Defaults to concert_singer for Spider or california_schools for BIRD")
    parser.add_argument("--bird-dev", type=Path, help="Extracted BIRD release directory containing dev.json and dev_databases/")
    parser.add_argument("--database-root", type=Path, help="Existing Spider database/ directory; skips archive download")
    parser.add_argument("--model", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    args.db_id = args.db_id or ("california_schools" if args.bird_dev else "concert_singer")
    bird_data = args.bird_dev.resolve() / "dev.json" if args.bird_dev else None
    dataset_id = "bird-dev" if bird_data else "xlangai/spider"
    root = Path(__file__).resolve().parents[1]
    data = root / "data"
    data.mkdir(exist_ok=True)
    lockfile = data / "sources.json"
    api = HfApi()
    if lockfile.exists():
        sources = json.loads(lockfile.read_text())
        if sources["model_id"] != args.model:
            parser.error("Model differs from data/sources.json; use a separate checkout for another model")
        if sources.get("dataset_id", "xlangai/spider") != dataset_id:
            parser.error("Dataset differs from data/sources.json; use a separate checkout for BIRD")
    else:
        sources = {"model_id": args.model, "model_revision": api.model_info(args.model).sha,
                   "dataset_id": dataset_id}
        if not bird_data:
            sources.update(dataset_revision=api.dataset_info("xlangai/spider").sha,
                           database_revision=api.dataset_info("HAL-9001/spider-databases").sha)
        lockfile.write_text(json.dumps(sources, indent=2) + "\n")
    snapshot_download(args.model, revision=sources["model_revision"], local_dir=root / "models" / "qwen",
                      ignore_patterns=["*.gguf", "*.bin", "*.h5", "*.msgpack"])
    if args.database_root:
        dbroot = args.database_root.resolve()
    elif bird_data:
        dbroot = bird_data.parent / "dev_databases"
    else:
        archive_dir = Path(snapshot_download("HAL-9001/spider-databases", repo_type="dataset",
                         revision=sources["database_revision"], allow_patterns=["spider_data.zip"]))
        archive = archive_dir / "spider_data.zip"
        sources["archive_sha256"] = hashlib.file_digest(archive.open("rb"), "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hashlib.sha256(archive.read_bytes()).hexdigest()
        destination = (data / "spider-files").resolve()
        destination.mkdir(exist_ok=True)
        with zipfile.ZipFile(archive) as z:
            for item in z.infolist():
                target = (destination / item.filename).resolve()
                if not target.is_relative_to(destination):
                    raise ValueError("Unsafe archive path")
            z.extractall(destination)
        dbroot = find_validation_database_root(destination, args.db_id)
    dbpath = dbroot / args.db_id / f"{args.db_id}.sqlite"
    tokenizer = None
    if bird_data:
        from transformers import AutoTokenizer

        raw = json.loads(bird_data.read_bytes())
        sources["dataset_revision"] = sha256(bird_data)
        tokenizer = AutoTokenizer.from_pretrained(root / "models" / "qwen", local_files_only=True)
    else:
        raw = load_dataset(dataset_id, revision=sources["dataset_revision"], split="validation")
    rows = []
    for index, item in enumerate(raw):
        if item["db_id"] != args.db_id:
            continue
        sql = item["SQL"] if bird_data else item["query"]
        gold = execute_query(dbpath, sql, max_rows=10000, max_chars=1000000)
        if not gold["ok"] or gold["truncated"]:
            continue
        evidence = (item.get("evidence") or "").strip() if bird_data else ""
        messages = build_messages(item["question"], dbpath, evidence or "None provided.")
        if tokenizer is not None and len(tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=True)) > PROMPT_TOKENS:
            continue
        rows.append({"data_source": "bird_smoke" if bird_data else "spider_smoke",
                     "agent_name": "spider_agent", "ability": "sql", "prompt": messages,
                     "reward_model": {"style": "rule", "ground_truth": json.dumps({
                         "db_id": args.db_id, "sql": sql,
                         "ordered": bool(re.search(r"\border\s+by\b", sql, re.I))})},
                     "extra_info": {"index": index, "db_id": args.db_id, "need_tools_kwargs": True,
                                    "tools_kwargs": tool_bindings(args.db_id),
                                    **({"evidence": evidence} if bird_data else {})}})
        if len(rows) >= args.limit:
            break
    if not rows:
        raise ValueError("No usable questions found")
    if bird_data and len(rows) != args.limit:
        raise ValueError(f"Expected {args.limit} usable BIRD questions but found {len(rows)}")
    Dataset.from_list(rows).to_parquet(str(data / "mini.parquet"))
    sources.update(database_root=str(dbroot), samples=len(rows), db_id=args.db_id,
                   database_sha256=sha256(dbpath))
    lockfile.write_text(json.dumps(sources, indent=2) + "\n")
    print(f"Prepared {len(rows)} questions. Submit scripts/perlmutter.sbatch with your account.")


if __name__ == "__main__":
    main()
