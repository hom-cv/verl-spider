# BIRD replay on Perlmutter

Job `62538603` ran 25 queries selected with shuffle seed 42, twice in the
same order. All 50 SQL calls succeeded and issued 183,240 positive-length
SQLite file reads across 10 databases.

```bash
gzip -dc reads.jsonl.gz | head -n 5
gzip -dc syscalls.log.gz | head -n 5
```

Use `query_id` in `reads.jsonl.gz` to look up a query in `queries.jsonl`.
The raw syscall log and manifest use relative paths in place of the original
scratch paths, and the manifest omits the compute node hostname.

The SQL and identifiers in `queries.jsonl` come from the
[BIRD team](https://bird-bench.github.io/)'s June 27, 2024 development split,
distributed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
The log selects and reorders benchmark entries, repeats them, and adds replay
metadata. The benchmark SQLite databases are available from the
[official BIRD dev archive](https://bird-bench.oss-cn-beijing.aliyuncs.com/dev.zip).
