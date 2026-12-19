"""Request/adopt durable Phase 4B STOP_AFTER_CURRENT handoff control."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from aicrops.phase4b_legacy_handoff import adopt_current_child_once  # noqa: E402
from aicrops.phase4b_stop_after_current import (  # noqa: E402
    StopRequest,
    request_stop_after_current,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--lineage", required=True)
    parser.add_argument("--state-year", required=True)
    parser.add_argument("--reason", required=True)
    parser.add_argument("--window")
    parser.add_argument("--child-pid", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--child-command-json", type=Path)
    parser.add_argument("--adopt-once", action="store_true")
    args = parser.parse_args()
    request = request_stop_after_current(
        args.control, StopRequest(args.lineage, args.state_year, args.reason)
    )
    if not args.adopt_once:
        print(json.dumps(request, indent=2, sort_keys=True))
        return 0
    if not all((args.window, args.output, args.child_command_json)):
        parser.error("--adopt-once requires --window, --output, and --child-command-json")
    command = json.loads(args.child_command_json.read_text(encoding="utf-8"))
    if not isinstance(command, list) or not all(isinstance(item, str) for item in command):
        parser.error("child command JSON must be a string list")
    record = adopt_current_child_once(
        control_path=args.control,
        lineage=args.lineage,
        state_year=args.state_year,
        window=args.window,
        child_pid=args.child_pid,
        output_path=args.output,
        child_command=command,
    )
    print(json.dumps(record, indent=2, sort_keys=True))
    return 0 if record.get("state") != "BLOCKED" else 2


if __name__ == "__main__":
    raise SystemExit(main())
