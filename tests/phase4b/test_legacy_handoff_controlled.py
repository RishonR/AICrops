from __future__ import annotations

import os
import socket
import subprocess
import sys
from pathlib import Path

from aicrops.phase4b_legacy_handoff import adopt_current_child_once, process_alive
from aicrops.phase4b_stop_after_current import StopState


def test_windows_style_legacy_parent_retirement_preserves_current_child(tmp_path: Path) -> None:
    """Controlled equivalent: parent blocks in wait; detached child has no parent pipe."""
    child = tmp_path / "child.py"
    parent = tmp_path / "parent.py"
    output = tmp_path / "week.json"
    child.write_text(
        "from pathlib import Path\n"
        "import json, socket, sys\n"
        "sock=socket.create_connection(('127.0.0.1', int(sys.argv[1])))\n"
        "assert sock.recv(1) == b'G'\n"
        "Path(sys.argv[2]).write_text(json.dumps({'status':'PASS','mismatch_count':0,"
        "'authority_key':'Indiana|2018_20180521','candidate_weekly_row':{'state':'Indiana'}}))\n",
        encoding="utf-8",
    )
    parent.write_text(
        "import subprocess, sys\n"
        "child=subprocess.Popen([sys.executable, sys.argv[1], sys.argv[2], sys.argv[3]],"
        " stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
        "print(child.pid, flush=True)\n"
        "raise SystemExit(child.wait())\n",
        encoding="utf-8",
    )
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        port = server.getsockname()[1]
        legacy = subprocess.Popen(
            [sys.executable, str(parent), str(child), str(port), str(output)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert legacy.stdout is not None
        child_pid = int(legacy.stdout.readline().strip())
        connection, _ = server.accept()
        with connection:
            assert process_alive(child_pid)

            # The controlled retirement is deliberately non-recursive: the child is untouched.
            legacy.terminate()
            legacy.wait(timeout=15)
            assert not process_alive(legacy.pid)
            assert process_alive(child_pid)
            connection.sendall(b"G")
    child_process = __import__("psutil").Process(child_pid)
    child_process.wait(timeout=15)
    assert output.is_file()

    control = tmp_path / "control.json"
    record = adopt_current_child_once(
        control_path=control,
        lineage="controlled-proof",
        state_year="indiana_2018",
        window="2018_20180521",
        child_pid=child_pid,
        output_path=output,
        child_command=[sys.executable, str(child)],
    )
    assert record["state"] == StopState.QUIESCED_AFTER_CURRENT
    assert record["requested_action"] == "STOP_AFTER_CURRENT"
    assert not process_alive(child_pid)
    assert os.path.exists(output)
