#!/usr/bin/env python3
"""The unit tests of the commit (`commit_tests` in src/qwen4.rs) on this Mac: the engine compiles for Windows only, so
the tests and the pure helpers they read are cut verbatim out of src/qwen4.rs into a scratch crate.

  pure.py cut    <engine worktree>    write the scratch crate and run cargo test in it
  pure.py mutate <engine worktree>    plant one defect at a time in a helper line and count the tests that fail
The scratch crate goes to $TMPDIR/q4commit_pure: nothing is written into the worktree."""
import os
import re
import subprocess
import sys

here = os.path.dirname(os.path.abspath(__file__))
CARGO = os.path.expanduser("~/.cargo/bin/cargo")
STOP = "/// The early stop of a chained draft"


def cut(wt):
    src = open(f"{wt}/src/qwen4.rs", encoding="utf-8").read()

    def between(a, b):
        assert src.count(a) == 1, a
        i = src.index(a)
        return src[i:src.index(b, i + len(a))]

    lines = src.splitlines()
    one = lambda needle: next(l for l in lines if l.startswith(needle))
    pieces = [
        one("const HC: usize"),
        one("const HYB_ROWS: usize"),
        one("const HYB_PAIRS: usize"),
        between("/// Environment switches, read once", "/// Rows a call may carry on the hybrid paths"),  # envv
        between("/// Snapshot rows a verify window may keep:", "/// How a rejected draft of a verify window is undone"),  # SNAP_ROWS_MAX, MTP_DRAFTS
        between("/// How a rejected draft of a verify window is undone", STOP),  # the commit's helpers
        between("/// Counters of the chained-draft step (issue #120)", "/// What one chained step committed"),  # MtpStats, the lines
        src[src.index("/// The commit of a verify window (`QWEN4_COMMIT`) without a GPU"):],  # commit_tests
    ]
    text = ("//! The commit's pure helpers and tests, cut verbatim out of src/qwen4.rs by scripts/q4commit/pure.py.\n"
            "#![allow(dead_code)]\nuse std::sync::{Mutex, OnceLock};\n\n" + "\n".join(pieces))
    d = os.path.join(os.environ.get("TMPDIR", "/tmp"), "q4commit_pure")
    os.makedirs(f"{d}/src", exist_ok=True)
    open(f"{d}/Cargo.toml", "w").write('[package]\nname = "q4commit_pure"\nversion = "0.0.0"\nedition = "2021"\npublish = false\n\n[profile.test]\nopt-level = 0\n')
    open(f"{d}/src/lib.rs", "w", encoding="utf-8").write(text)
    tests = re.findall(r"^    fn (\w+)\(\)", text, re.M)
    print(f"scratch crate {d}: {len(text.splitlines())} lines from {len(pieces)} pieces, {len(tests)} functions in the test module")
    return d, text


def run(d):
    return subprocess.run([CARGO, "test"], cwd=d, capture_output=True, text=True)


# (name, exact helper text, what replaces it)
K = [
    ("commit_replay: all rows kept replays them", "    (keep < rows).then_some((0, keep))", "    (keep <= rows).then_some((0, keep))"),
    ("commit_replay: the replay starts at row 1", "    (keep < rows).then_some((0, keep))", "    (keep < rows).then_some((1, keep.saturating_sub(1)))"),
    ("commit_replay: the replay forgets the last kept row", "    (keep < rows).then_some((0, keep))", "    (keep < rows).then_some((0, keep - 1))"),
    ("commit_row_bytes: a kept row counted double", "    (n_gdn * nq * 4, (n_embd + HC + 1) * 4)", "    (n_gdn * nq * 8, (n_embd + HC + 1) * 4)"),
    ("commit_row_bytes: the PLE mean of a row forgotten", "    (n_gdn * nq * 4, (n_embd + HC + 1) * 4)", "    (n_gdn * nq * 4, (n_embd + HC) * 4)"),
    ("keep_bytes: room for the drafts only", "n_gdn * WINDOW_ROWS_MAX * nq * 4 }", "n_gdn * SNAP_ROWS_MAX * nq * 4 }"),
    ("WINDOW_ROWS_MAX: one row more than a window has", "const WINDOW_ROWS_MAX: usize = SNAP_ROWS_MAX + 1;", "const WINDOW_ROWS_MAX: usize = SNAP_ROWS_MAX + 2;"),
    ("snap_rows_alloc: two rows with the commit", "        Roll::Commit => 1,", "        Roll::Commit => 2,"),
    ("snap_rows_alloc: the commit keeps a row a draft", "        Roll::Commit => 1,", "        Roll::Commit => drafts.clamp(1, SNAP_ROWS_MAX),"),
    ("snap_rows_alloc: the check forgets the state before the window", "        Roll::CommitChecked => drafts.clamp(1, SNAP_ROWS_MAX) + 1,", "        Roll::CommitChecked => drafts.clamp(1, SNAP_ROWS_MAX),"),
    ("snap_rows_alloc: the check gives one row a draft only", "        Roll::CommitChecked => drafts.clamp(1, SNAP_ROWS_MAX) + 1,", "        Roll::CommitChecked => 2,"),
    ("snap_rows_alloc: off, one row whatever the drafts", "        Roll::Snap => drafts.clamp(1, SNAP_ROWS_MAX),", "        Roll::Snap => 1,"),
    ("check_slot: one slot too far", "    (roll == Roll::CommitChecked).then_some(keep)", "    (roll == Roll::CommitChecked).then_some(keep + 1)"),
    ("check_slot: one slot too near", "    (roll == Roll::CommitChecked).then_some(keep)", "    (roll == Roll::CommitChecked).then_some(keep.saturating_sub(1))"),
    ("check_slot: read without the check", "    (roll == Roll::CommitChecked).then_some(keep)", "    roll.commit().then_some(keep)"),
    ("mtp_extra_bytes: the kept rows are free", " * (snap_row.0 + snap_row.1) + if roll.commit() { keep } else { 0 }", " * (snap_row.0 + snap_row.1)"),
    ("mtp_extra_bytes: the first snapshot row counted too", "    (snap_rows_alloc(drafts, roll) - 1) * (snap_row.0 + snap_row.1)", "    snap_rows_alloc(drafts, roll) * (snap_row.0 + snap_row.1)"),
    ("mtp_extra_bytes: the PLE row of a snapshot forgotten", " * (snap_row.0 + snap_row.1) + if roll.commit()", " * (snap_row.0) + if roll.commit()"),
    ("mtp_extra_bytes: the check's replay rows are free", "+ if roll.commit() { keep } else { 0 }", "+ if roll == Roll::Commit { keep } else { 0 }"),
    ("snap_mode: the commit passes the kernels 1", "    if !snap { 0 } else if roll == Roll::Commit { SNAP_PRE_PASS } else {", "    if !snap { 0 } else if roll == Roll::Commit { 1 } else {"),
    ("snap_mode: a plain pass keeps the state with the commit", "    if !snap { 0 } else if roll == Roll::Commit { SNAP_PRE_PASS } else {",
     "    if !snap { if roll.commit() { SNAP_PRE_PASS } else { 0 } } else if roll == Roll::Commit { SNAP_PRE_PASS } else {"),
    ("snap_mode: switch off, one slot whatever the drafts", " else { rows.clamp(1, SNAP_ROWS_MAX) as i32 }", " else { 1 }"),
    ("snap_mode: the check passes the kernels the commit's mode", "    if !snap { 0 } else if roll == Roll::Commit { SNAP_PRE_PASS } else {", "    if !snap { 0 } else if roll.commit() { SNAP_PRE_PASS } else {"),
    ("roll_of: any value of the check switches it on", '    if check == Some("1") { Roll::CommitChecked }', "    if check.is_some() { Roll::CommitChecked }"),
    ("roll_of: any value of the commit switches it on", 'else if commit == Some("1") { Roll::Commit }', "else if commit.is_some() { Roll::Commit }"),
    ("roll_of: the commit wins over the check", '    if check == Some("1") { Roll::CommitChecked } else if commit == Some("1") { Roll::Commit } else { Roll::Snap }',
     '    if commit == Some("1") { Roll::Commit } else if check == Some("1") { Roll::CommitChecked } else { Roll::Snap }'),
    ("roll_env: the two switches swapped", "roll_of(get(ENV_COMMIT), get(ENV_CHECK))", "roll_of(get(ENV_CHECK), get(ENV_COMMIT))"),
    ("roll_env: the check read under another name", 'const ENV_CHECK: &str = "QWEN4_COMMIT_CHECK";', 'const ENV_CHECK: &str = "QWEN4_COMMIT_CHK";'),
    ("roll_env: the commit read under another name", 'const ENV_COMMIT: &str = "QWEN4_COMMIT";', 'const ENV_COMMIT: &str = "QWEN4_COMMIT_ALL";'),
    ("Roll::commit: the check is not a commit", "    fn commit(self) -> bool { self != Roll::Snap }", "    fn commit(self) -> bool { self == Roll::Commit }"),
    ("commit_check_line_of: commits and differing ones swapped", 'compared with the snapshot of the row each kept, {} of them differ{}", n, d,', 'compared with the snapshot of the row each kept, {} of them differ{}", d, n,'),
    ("commit_check_line_of: the verdict printed when some differ", '        if n > 0 && d == 0 { " (bit for bit the same)" } else { "" })', '        if n > 0 { " (bit for bit the same)" } else { "" })'),
    ("commit_check_line_of: the verdict printed with nothing compared", '        if n > 0 && d == 0 { " (bit for bit the same)" } else { "" })', '        if d == 0 { " (bit for bit the same)" } else { "" })'),
    ("ids_hash: another FNV prime", "            h = h.wrapping_mul(0x100000001b3);\n        }\n    }\n    h\n}", "            h = h.wrapping_mul(0x100000001b5);\n        }\n    }\n    h\n}"),
    ("ids_hash: the id's bytes read big-endian", "        for b in id.to_le_bytes() {", "        for b in id.to_be_bytes() {"),
    ("ids_hash: the xor left out", "            h ^= b as u64;\n            h = h.wrapping_mul(0x100000001b3);\n        }\n    }\n    h\n}", "            h = h.wrapping_mul(0x100000001b3);\n        }\n    }\n    h\n}"),
    ("mtp_commit_line: rows and steps swapped", 'format!("; commit replayed {} steps ({} rows)", stats.commits, stats.commit_rows)', 'format!("; commit replayed {} steps ({} rows)", stats.commit_rows, stats.commits)'),
    ("mtp_commit_line: printed with the switch off", '    if commit { format!("; commit replayed', '    if true { format!("; commit replayed'),
    ("gen_ids_line: the count of the ids wrong", 'format!("[qwen4] generated {} ids, hash {:016x}: {}", ids.len(),', 'format!("[qwen4] generated {} ids, hash {:016x}: {}", ids.len() + 1,'),
]

def mutate(wt):
    d, src = cut(wt)
    unseen = 0
    for name, a, b in K:
        assert src.count(a) == 1, (name, src.count(a))
        open(f"{d}/src/lib.rs", "w", encoding="utf-8").write(src.replace(a, b))
        r = run(d)
        failed = sorted(set(re.findall(r"^test commit_tests::(\S+) \.\.\. FAILED", r.stdout, re.M)))
        unseen += not failed
        print(f"{len(failed):2d} tests fail: {name}" + ("" if failed else "   <-- NOT SEEN"))
        for t in failed[:3]:
            print("      ", t)
    open(f"{d}/src/lib.rs", "w", encoding="utf-8").write(src)
    r = run(d)
    print("the restored text:", re.findall(r"test result: .*", r.stdout)[0])
    print(f"{len(K)} defects, {unseen} not seen")
    return 1 if unseen or r.returncode else 0


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("cut", "mutate"):
        sys.exit(__doc__)
    wt = sys.argv[2]
    if sys.argv[1] == "cut":
        d, _ = cut(wt)
        r = run(d)
        print("\n".join(l for l in r.stdout.splitlines() if l.startswith("test ") or "test result" in l or "panicked" in l))
        sys.exit(r.returncode)
    sys.exit(mutate(wt))
