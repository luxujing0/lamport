"""Use 'engine-python serve ...' on Windows. Keep vLLM and its workers in one job.

The lifecycle follows ../rtx4060_ab/serve. The guard also runs between the two
starts made internally by the stock bench CLI. Do not rewrite any launch flags.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock, Thread


def attach():
    import psutil
    import win32api
    import win32job

    parent = psutil.Process().parent()
    if parent is None:
        raise RuntimeError("missing launcher")
    job = win32job.CreateJobObject(None, "")
    kind = win32job.JobObjectExtendedLimitInformation
    info = win32job.QueryInformationJobObject(job, kind)
    info["BasicLimitInformation"]["LimitFlags"] |= win32job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    win32job.SetInformationJobObject(job, kind, info)
    win32job.AssignProcessToJobObject(job, win32api.GetCurrentProcess())

    def watch_parent(process):
        process.wait()
        os._exit(0)

    # In a Windows venv the immediate parent can be a redirector. Watch the
    # outer collector too, in case it exits without stopping its children.
    owner = psutil.Process(int(os.environ.pop("PAIR_OWNER_PID")))
    for process in {owner, parent}:
        Thread(target=watch_parent, args=(process,), daemon=True).start()
    return job


def monitor(args):
    from counters import FINISH, GAUGES, TOTALS, read
    from guard import cool, require, safe, snapshot

    require(args.count("--host") == args.count("--port") == 1, "one endpoint")
    require(args[args.index("--host") + 1] == "127.0.0.1", "loopback only")
    require(not any(a.startswith(("--host=", "--port=")) for a in args), "endpoint override")
    port = int(args[args.index("--port") + 1])
    tag = os.environ.pop("PAIR_TRACE")
    require(re.fullmatch("[a-z0-9]+", tag), "capture name")
    if tag == "primary":
        tag += "p" if "--max-num-seqs" in args else "d"
    path = Path(tag + ".trace")
    start = cool()
    origin = time.perf_counter()
    header = dict(
        utc=datetime.now(timezone.utc).isoformat(),
        origin=origin,
        args=args,
        device=os.environ.get("CUDA_VISIBLE_DEVICES"),
        before=start,
    )
    with path.open("x", encoding="utf8") as f:
        print(json.dumps(header, separators=(",", ":")), file=f)

    lock = Lock()

    def write(kind, data):
        with lock, path.open("a", encoding="utf8") as f:
            row = [round(time.perf_counter() - origin, 3), kind, data]
            print(json.dumps(row, separators=(",", ":"), allow_nan=False), file=f)

    def guard():
        try:
            while True:
                time.sleep(2)
                info = snapshot()
                write("gpu", info)
                safe(info)
        except Exception as exc:
            try:
                write("stop", type(exc).__name__)
            finally:
                os._exit(90)

    def gauges():
        seen = False
        while True:
            time.sleep(0.25)
            row, config = read(port)
            if config and not seen:
                write("cache", config)
                seen = True
            if row:
                write("poll", [row.get(k) for k in (*GAUGES, *TOTALS[:4], *FINISH)])

    Thread(target=guard, daemon=True).start()
    Thread(target=gauges, daemon=True).start()


if __name__ == "__main__":
    job = attach()
    os.environ.pop("PYTHONPATH", None)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    monitor(sys.argv[1:])
    sys.path.pop(0)
    sys.argv[0:1] = ["vllm", "serve"]
    from vllm.entrypoints.cli.main import main

    main()
