# Extended BIRD traces on Perlmutter

Each directory contains ordered SQLite file reads, the raw syscall log, a
query log, a run manifest, and cache-pressure results. The three synthetic
workloads also include the SQL input as `workload.json`.

| Trace | Slurm job | SQL calls | Reads | Unique 4 KiB footprint | 512 MiB LRU evictions | 1 GiB LRU evictions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Full dev](full-dev/) | 62564902 | 1,534 | 12,838,250 | 809 MiB | 2,475,732 | 0 |
| [Table scans](table-scans/) | 62564863 | 150 | 1,566,604 | 1,014 MiB | 388,200 | 0 |
| [Page sweep](page-sweep/) | 62565076 | 22 | 942,336 | 1,010 MiB | 385,940 | 0 |
| [Mixed pressure](mixed-pressure/) | 62565622 | 172 | 2,508,940 | 1,040 MiB | 778,325 | 68,025 |

Each LRU run starts with an empty cache and keys blocks by database and block
index. With 4 KiB blocks, the 512 MiB and 1 GiB capacities correspond to
`--high-watermark-bytes=536870912` and `--high-watermark-bytes=1073741824`.
Exact eviction counts depend on the simulator's admission and eviction rules.

From this directory, use Zstandard to stream the mixed trace in order:

```bash
zstd -dc mixed-pressure/reads.*.jsonl.zst | head -n 5
zstd -dc mixed-pressure/reads.*.jsonl.zst > mixed-pressure-reads.jsonl
```

Use the same command with another run directory or with the
`syscalls.*.log.zst` parts. Numbered parts preserve line order and their
decompressed output can be concatenated directly. Join on `query_id` to look
up the SQL in `queries.jsonl`. Published raw logs and manifests use relative
paths for the staged data, and manifests omit the compute node hostname.

The full dev replay uses 1,534 entries from the
[BIRD team's June 27, 2024 development split](https://bird-bench.github.io/),
shuffled with seed 42. Three queries hit the 30-second timeout. Their reads
up to that point are included. The generated table scans, page sweep and
mixed workload each ran twice against all 11 dev databases.

BIRD SQL and identifiers in the full dev query log are distributed under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The log
reorders benchmark entries and adds execution metadata.
