"""Replay BIRD gold SQL and collect Linux SQLite database-read system calls."""

import argparse
from collections import Counter
from contextlib import closing
import hashlib
import json
import math
from pathlib import Path
import platform
import random
import re
import shutil
import sqlite3
import subprocess
import sys
import time

from spider_trace.provenance import sha256
from spider_trace.sql import connect, database_path


CALL = re.compile(
    r"(?P<timestamp>\d+\.\d+) (?P<call>pread64|read|write)\(\d+<(?P<path>[^>]+)>, "
    r"(?P<args>.*)\)\s+= (?P<result>-?\d+)(?: [^<]*)? <(?P<duration>\d+\.\d+)>"
)
RANGE = re.compile(r".*, (\d+), (\d+)")
TRACE_NOTICE = re.compile(r"\d+\.\d+ (?:--- SIG\w+ |\+\+\+ exited with 0 \+\+\+)")


def workload(dataset, db_id, limit, shuffle_seed):
    samples = json.loads(dataset)
    if not isinstance(samples, list):
        raise ValueError("Expected a BIRD JSON array")
    queries = []
    for index, sample in enumerate(samples):
        if db_id is not None and sample["db_id"] != db_id:
            continue
        if not isinstance(sample["SQL"], str) or not sample["SQL"].strip():
            raise ValueError(f"Missing SQL at dataset index {index}")
        queries.append({
            "dataset_index": index, "question_id": sample.get("question_id"),
            "db_id": sample["db_id"], "sql": sample["SQL"],
        })
    if not queries:
        raise ValueError("No matching BIRD queries")
    if shuffle_seed is not None:
        random.Random(shuffle_seed).shuffle(queries)
    return queries[:limit]


def authorize(action, arg1, arg2, database, source):
    if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_RECURSIVE):
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_FUNCTION and (arg2 or "").lower() != "load_extension":
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def execute(path, sql, timeout):
    start = time.monotonic_ns()
    deadline = start + int(timeout * 1_000_000_000)
    expired = False

    def check_deadline():
        nonlocal expired
        expired = time.monotonic_ns() >= deadline
        return expired

    try:
        with closing(connect(path, immutable=True)) as conn:
            conn.execute("PRAGMA mmap_size=0")
            conn.execute("PRAGMA query_only=ON")
            conn.execute("PRAGMA trusted_schema=OFF")
            conn.set_authorizer(authorize)
            conn.set_progress_handler(check_deadline, 1000)
            cursor = conn.execute(sql)
            row_count = 0
            while batch := cursor.fetchmany(1024):
                row_count += len(batch)
        outcome = {"status": "ok", "rows": row_count}
    except sqlite3.Error as exc:
        outcome = {"status": "timeout" if expired else "error", "error": str(exc)}
    return {**outcome, "elapsed_ns": time.monotonic_ns() - start}


def replay(plan, query_log):
    query_id = 0
    with query_log.open("wb", buffering=0) as log:
        for pass_index in range(plan["passes"]):
            for query in plan["queries"]:
                outcome = execute(plan["paths"][query["db_id"]], query["sql"], plan["timeout"])
                event = {**query, **outcome, "query_id": query_id, "pass_index": pass_index}
                record = (json.dumps(event) + "\n").encode()
                # Each write is the end marker for one serial query in strace.
                if log.write(record) != len(record):
                    raise OSError("Incomplete query log write")
                query_id += 1


def microseconds(decimal_seconds):
    seconds, fraction = decimal_seconds.split(".")
    return int(seconds) * 1_000_000 + int(fraction.ljust(6, "0"))


def normalize(raw, query_log, output, paths, expected_queries):
    """Stream the raw trace and join reads to queries in syscall order."""
    db_ids = {path: db_id for db_id, path in paths.items()}
    counts = Counter()
    with raw.open() as trace, query_log.open("rb") as queries, output.open("w") as reads:
        record = queries.readline()
        event = json.loads(record) if record else None
        for number, line in enumerate(trace, 1):
            if TRACE_NOTICE.match(line):
                continue
            call = CALL.fullmatch(line.rstrip())
            if call is None or event is None:
                raise ValueError(f"Unexpected syscall trace line {number}")
            path = call["path"]
            result = int(call["result"])
            if call["call"] == "write" and path == str(query_log):
                if result != len(record) or event["query_id"] != counts["queries"]:
                    raise ValueError(f"Invalid query end marker at trace line {number}")
                counts["queries"] += 1
                counts[event["status"]] += 1
                record = queries.readline()
                event = json.loads(record) if record else None
                continue
            span = RANGE.fullmatch(call["args"])
            if call["call"] != "pread64" or db_ids.get(path) != event["db_id"] or span is None:
                raise ValueError(f"Unexpected database I/O at trace line {number}")
            requested, offset = map(int, span.groups())
            if result > requested:
                raise ValueError(f"Invalid byte count at trace line {number}")
            if result <= 0:
                counts["failed_reads" if result < 0 else "empty_reads"] += 1
                continue
            read = {
                "seq": counts["reads"], "query_id": event["query_id"], "db_id": event["db_id"],
                "timestamp_us": microseconds(call["timestamp"]),
                "duration_us": microseconds(call["duration"]),
                "offset": offset, "requested_bytes": requested, "bytes_read": result,
            }
            reads.write(json.dumps(read) + "\n")
            counts["reads"] += 1
            counts["bytes_read"] += result
    if event is not None or counts["queries"] != expected_queries or not counts["reads"]:
        raise ValueError("Trace is incomplete or contains no database reads")
    return dict(counts)


def snapshot(path):
    if any(Path(f"{path}-{suffix}").exists() for suffix in ("wal", "shm", "journal")):
        raise ValueError(f"Use a fixed database without journal/WAL sidecars: {path}")
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def capture(args):
    strace = shutil.which("strace")
    if sys.platform != "linux" or strace is None:
        raise ValueError("Trace capture needs Linux and strace on PATH")
    dataset = args.dataset.resolve().read_bytes()
    queries = workload(dataset, args.db_id, args.limit, args.shuffle_seed)
    paths = {
        db_id: database_path(args.database_root, db_id)
        for db_id in sorted({query["db_id"] for query in queries})
    }
    if len(set(paths.values())) != len(paths):
        raise ValueError("Database IDs must resolve to distinct paths")
    before = {db_id: snapshot(path) for db_id, path in paths.items()}
    output = args.output.resolve()
    query_log = output / "queries.jsonl"
    trace_paths = [query_log, *paths.values()]
    if any(not str(path).isascii() or re.search(r'[<>"\\\x00-\x1f\x7f]', str(path))
           for path in trace_paths):
        raise ValueError("Trace paths must use printable ASCII and avoid angle brackets, quotes and backslashes")
    output.mkdir(parents=True, exist_ok=False)
    query_log.touch()
    raw = output / "syscalls.log"
    command = [strace, "-ttt", "-T", "-y", "-s", "0", "-e", "trace=pread64,read,write",
               "-o", str(raw)]
    for path in trace_paths:
        command.extend(["-P", str(path)])
    command.extend([sys.executable, "-m", "spider_trace.bird_trace", "_replay", str(query_log)])
    plan = {
        "queries": queries, "paths": {db_id: str(path) for db_id, path in paths.items()},
        "passes": args.passes, "timeout": args.timeout,
    }
    subprocess.run(command, input=json.dumps(plan), text=True, check=True)
    temporary_reads = output / "reads.jsonl.partial"
    counts = normalize(raw, query_log, temporary_reads, plan["paths"], len(queries) * args.passes)
    if not counts.get("ok"):
        raise ValueError("Every SQL call failed; see queries.jsonl")

    # Hash the database files after capture to avoid warming them with a full scan first.
    databases = {db_id: {"path": str(path), "size_bytes": before[db_id][2], "sha256": sha256(path)}
                 for db_id, path in paths.items()}
    if before != {db_id: snapshot(path) for db_id, path in paths.items()}:
        raise ValueError("A database changed during capture; rerun against fixed snapshots")
    manifest = {
        "format_version": 1, "dataset": str(args.dataset.resolve()),
        "dataset_sha256": hashlib.sha256(dataset).hexdigest(), "databases": databases,
        "counts": counts, "db_id_filter": args.db_id, "limit_per_pass": args.limit,
        "passes": args.passes, "shuffle_seed": args.shuffle_seed,
        "timeout_seconds": args.timeout, "connection_scope": "query", "sqlite_mmap_bytes": 0,
        "sqlite_immutable": True,
        "host": platform.node(), "kernel": platform.release(), "python": platform.python_version(),
        "sqlite": sqlite3.sqlite_version,
        "strace": subprocess.check_output([strace, "-V"], text=True).splitlines()[0],
        "collector_sha256": sha256(Path(__file__)),
    }
    temporary_manifest = output / "manifest.json.partial"
    temporary_manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    temporary_reads.rename(output / "reads.jsonl")
    temporary_manifest.rename(output / "manifest.json")
    print(f"{output}: {counts['queries']} queries, {counts['ok']} successful, {counts['reads']} reads")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path, help="BIRD dev.json")
    parser.add_argument("--database-root", required=True, type=Path, help="BIRD dev_databases directory")
    parser.add_argument("--output", required=True, type=Path, help="New directory for trace artifacts")
    parser.add_argument("--db-id", help="Only replay this database")
    parser.add_argument("--limit", type=int, help="Maximum SQL calls per pass")
    parser.add_argument("--passes", type=int, default=1, help="Number of passes over the same ordered workload")
    parser.add_argument("--shuffle-seed", type=int, help="Shuffle once before applying the limit")
    parser.add_argument("--timeout", type=float, default=30, help="Cooperative SQLite timeout per query in seconds")
    args = parser.parse_args()
    if (args.limit is not None and args.limit <= 0 or args.passes <= 0
            or not math.isfinite(args.timeout) or args.timeout <= 0):
        parser.error("Limit, passes, and timeout must be positive and finite")
    try:
        capture(args)
    except (KeyError, OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"BIRD trace failed: {exc}\n")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "_replay":
        replay(json.load(sys.stdin), Path(sys.argv[2]))
    else:
        main()
