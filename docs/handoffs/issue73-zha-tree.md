# Issue #73 — ZHA multi-level summary tree (worker ztree-worker)

## Decisions
- DRAFT skeleton opened at dispatch (owner-directed); design note lands with the 2-level prototype.

## Measured vs inferred
- Nothing measured by the worker (workers never run hardware). Manager-measured start point: 1M VRAM 1359 MiB, one-level tail linear in 16,384 chunks.

## Untested risks
- Skeleton only: no code changed yet.

## Next step
- Read paper arXiv 2610.42112 tree construction + traversal + performance model; write the design note; build the 2-level prototype behind `STRATA8GB_ZHA_TREE`.
