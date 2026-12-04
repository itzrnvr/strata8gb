# Issue 74 — BasinKV PREFILL speed (worker bpf-worker)

Scope: the basin prefill path only (64-row tiles, cheaper block scoring, a promote that does not stall the
main stream per chunk). Hard core B (async decode prefetch) is NOT in this branch. Draft opened at dispatch.

## Decisions
- (in progress — this file is rewritten at delivery)

## Measured vs inferred
- (in progress — nothing was built or run by the worker)

## Untested risks
- (in progress)

## Next step
- Manager: `cargo check`, then Tier 0 `--self-test-cuda` on the head named in the delivery comment.
