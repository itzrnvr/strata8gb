#!/usr/bin/env python3
"""List Studio request traces or export one request from a read-only SQLite connection."""

import argparse
import json
from pathlib import Path
import sqlite3
import zlib


def export_trace(db, run_id, request_id, output):
    identity = (run_id, request_id)
    request = db.execute(
        "SELECT * FROM requests WHERE run_id=? AND request_id=?", identity
    ).fetchone()
    if request is None:
        raise SystemExit("Request not found")
    output.mkdir()
    metadata = dict(request)
    for key in ("result", "request_headers", "response_headers"):
        if metadata[key] is not None:
            metadata[key] = json.loads(metadata[key])
    (output / "request.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    with (output / "events.jsonl").open("w", encoding="utf-8") as events:
        for row in db.execute(
            "SELECT at,kind,data,system_zlib FROM request_events "
            "WHERE run_id=? AND request_id=? ORDER BY id", identity,
        ):
            event = {"at": row["at"], "kind": row["kind"], "request": json.loads(row["data"])}
            if row["system_zlib"] is not None:
                event["system"] = json.loads(zlib.decompress(row["system_zlib"]))
            events.write(json.dumps(event) + "\n")
    for direction in ("request", "response"):
        with (output / (direction + ".body")).open("wb") as raw:
            for row in db.execute(
                "SELECT bytes_zlib FROM trace_blocks JOIN trace_blobs USING (digest) "
                "WHERE run_id=? AND request_id=? AND direction=? ORDER BY seq",
                (*identity, direction),
            ):
                raw.write(zlib.decompress(row["bytes_zlib"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    listing = commands.add_parser("list", help="Print request records as JSON lines")
    listing.add_argument("--session")
    export = commands.add_parser("export", help="Write metadata, events and original body bytes")
    export.add_argument("run_id")
    export.add_argument("request_id", type=int)
    export.add_argument("output", type=Path, help="New directory for the exported trace")
    args = parser.parse_args()
    with sqlite3.connect(args.database.resolve().as_uri() + "?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")  # Keep metadata and bodies on the same snapshot during a live export.
        if args.command == "export":
            export_trace(db, args.run_id, args.request_id, args.output)
        else:
            for row in db.execute(
                "SELECT * FROM requests WHERE (? IS NULL OR session_id=?) "
                "ORDER BY started_at DESC, request_id DESC", (args.session, args.session),
            ):
                print(json.dumps(dict(row)))


if __name__ == "__main__":
    main()
