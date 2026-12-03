from contextlib import closing
import json
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import unittest

from spider_trace.bird_trace import normalize


class BirdTraceTest(unittest.TestCase):
    def test_short_empty_and_failed_reads_preserve_query_boundaries(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            query_log = root / "queries.jsonl"
            records = [
                json.dumps({"query_id": index, "db_id": "bird", "status": status}) + "\n"
                for index, status in enumerate(("ok", "error"))
            ]
            query_log.write_text("".join(records))
            database = root / "bird.sqlite"
            raw = root / "syscalls.log"
            raw.write_text(
                f'1.000001 pread64(4<{database}>, ""..., 4096, 4096) = 1024 <0.000010>\n'
                f'1.000020 pread64(4<{database}>, "", 4096, 8192) = 0 <0.000010>\n'
                f'1.000040 write(3<{query_log}>, ""..., {len(records[0])})'
                f' = {len(records[0])} <0.000010>\n'
                f'1.000060 pread64(4<{database}>, 0xffff, 100, 0) = -1 EIO (I/O error) <0.000010>\n'
                f'1.000080 pread64(4<{database}>, ""..., 100, 0) = 100 <0.000010>\n'
                f'1.000090 write(3<{query_log}>, ""..., {len(records[1])})'
                f' = {len(records[1])} <0.000010>\n'
                '1.000100 +++ exited with 0 +++\n'
            )
            output = root / "reads.jsonl"
            counts = normalize(raw, query_log, output, {"bird": str(database)}, 2)
            reads = [json.loads(line) for line in output.read_text().splitlines()]
            self.assertEqual(counts, {"queries": 2, "ok": 1, "error": 1, "reads": 2,
                                      "bytes_read": 1124, "empty_reads": 1, "failed_reads": 1})
            self.assertEqual([(r["seq"], r["query_id"], r["offset"], r["bytes_read"]) for r in reads],
                             [(0, 0, 4096, 1024), (1, 1, 0, 100)])
            self.assertEqual(reads[0]["timestamp_us"], 1000001)
            self.assertEqual(reads[0]["duration_us"], 10)
            with self.assertRaisesRegex(ValueError, "incomplete"):
                normalize(raw, query_log, output, {"bird": str(database)}, 3)

    @unittest.skipUnless(sys.platform == "linux" and shutil.which("strace"), "requires Linux strace")
    def test_capture_two_databases_and_repeated_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for db_id, row_count in (("first", 3000), ("second", 20)):
                db_dir = root / db_id
                db_dir.mkdir()
                with closing(sqlite3.connect(db_dir / f"{db_id}.sqlite")) as db, db:
                    if db_id == "first":
                        db.execute("PRAGMA journal_mode=WAL")
                    db.execute("CREATE TABLE items(value TEXT)")
                    db.executemany("INSERT INTO items VALUES (?)", [("x" * 200,)] * row_count)
            dataset = root / "dev.json"
            dataset.write_text(json.dumps([
                {"db_id": "first", "SQL": "SELECT value FROM items"},
                {"db_id": "second", "SQL": "SELECT count(*) FROM items"},
                {"db_id": "first", "SQL": "DELETE FROM items"},
            ]))
            output = root / "trace with spaces"
            completed = subprocess.run([
                sys.executable, "-m", "spider_trace.bird_trace",
                "--dataset", str(dataset), "--database-root", str(root),
                "--output", str(output), "--passes", "2",
            ], capture_output=True, text=True)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            manifest = json.loads((output / "manifest.json").read_text())
            queries = [json.loads(line) for line in (output / "queries.jsonl").read_text().splitlines()]
            reads = [json.loads(line) for line in (output / "reads.jsonl").read_text().splitlines()]
            self.assertEqual(manifest["counts"]["ok"], 4)
            self.assertEqual(manifest["counts"]["error"], 2)
            self.assertEqual([q.get("rows") for q in queries], [3000, 1, None, 3000, 1, None])
            self.assertFalse(list((root / "first").glob("*.sqlite-*")))
            self.assertTrue({0, 1, 3, 4}.issubset({read["query_id"] for read in reads}))
            self.assertEqual([read["seq"] for read in reads], list(range(len(reads))))
            for read in reads:
                self.assertEqual(read["db_id"], queries[read["query_id"]]["db_id"])
