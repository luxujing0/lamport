"""Unscored intervention on an existing stream. See TRIGGER.md before running."""

from __future__ import annotations

import argparse
import copy
import http.client
import itertools
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

from capture import access, launches, measure, pack, server
from counters import TOTALS, boundary
from design import HOST, MODEL, PORT, Cell
from guard import require
from lamport import bench, serve

BLOCKS = ("RDCPH", "CHDPR", "RHPCD", "PDHCR")
SIZES = (13, 959, 1919)


def assignments(block):
    require(1 <= block <= 4, "block 1..4")
    fixed = Cell(30, 60, 507100 + block, 1920, 128)
    for j, arm in enumerate(BLOCKS[block - 1], 1):
        yield f"pause{block}{j}", arm, fixed


def control(plans, arm):
    require(arm in tuple("DCHPR"), "unknown arm")
    if arm in plans:
        return plans[arm]
    # These are controls, not planner outputs. Only vary the two flags.
    spec = copy.deepcopy(plans["D"])
    if arm == "H":
        spec["args"] += ["--cpu-offload-gb", "0.82"]
    else:
        spec["args"][2:2] = ["--max-num-seqs", "14" if arm == "R" else "30"]
    serve.validate(spec)
    return spec


def plan_triplets(block):
    order = list(itertools.permutations(SIZES))
    random.Random(507200 + block).shuffle(order)
    return [SIZES, *order]


def prompts(block, index):
    rng = random.Random(507300 + 10 * block + index)
    return tuple([rng.randrange(*bench.TOKEN_IDS) for _ in range(n)] for n in (128, max(SIZES)))


def unpack_events(response, inputs, outputs, clock, release=None):
    times = []
    batches = []
    usage = None
    for line in response:
        if not line.startswith(b"data:"):
            continue
        arrived = clock()
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        event = json.loads(data)
        require("error" not in event, "server stream error")
        if event.get("usage"):
            usage = event["usage"]
        choices = event.get("choices") or []
        if choices:
            (choice,) = choices
            tokens = choice.get("token_ids") or []
            require(isinstance(tokens, list), "expected streaming token IDs")
            if tokens:
                batches.append(len(tokens))
            previous = len(times)
            times.extend([arrived] * len(tokens))
            if release is not None and previous < 12 <= len(times):
                release.set()
    else:
        raise ValueError("incomplete stream")
    require(usage and usage["prompt_tokens"] == inputs, "prompt length")
    require(len(times) == usage["completion_tokens"] == outputs, "generation length")
    return times, batches


def message(prompt, count):
    return pack(
        dict(
            model=MODEL,
            prompt=prompt,
            min_tokens=count,
            max_tokens=count,
            ignore_eos=True,
            temperature=0.0,
            stream=True,
            return_token_ids=True,
            stream_options={"include_usage": True},
        )
    )


def observe(meter, other):
    gate, waiting = Event(), Event()
    origin = time.perf_counter()

    def clock():
        return time.perf_counter() - origin

    def stream(prompt, n, first):
        body = message(prompt, n)
        conn = http.client.HTTPConnection(HOST, PORT, timeout=90)
        try:
            if not first:
                waiting.set()
                require(gate.wait(90), "no trigger")
            sent = clock()
            conn.request(
                "POST",
                "/v1/completions",
                body=body,
                headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
            )
            res = conn.getresponse()
            require(res.status == 200, "HTTP response")
            times, batches = unpack_events(res, len(prompt), n, clock, gate if first else None)
            return dict(send=sent, times=times, events=batches, end=clock())
        finally:
            conn.close()

    with ThreadPoolExecutor(max_workers=1) as pool:
        new = pool.submit(stream, other, 4, False)
        require(waiting.wait(5), "client setup")
        active = stream(meter, 56, True)
        return dict(meter=active, other=new.result())


def run(block, exe, first):
    plans = launches("plan")
    for path in ("ab.json", "observations.jsonl", "telemetry.jsonl", "secondary.jsonl"):
        require(Path(path).is_file() and Path(path).stat().st_size, "archive earlier studies first")
    for i in range(1, block + 1):
        for j, (tag, arm, fixed) in enumerate(assignments(i), 1):
            if i < block or j < first:
                require(
                    Path(tag + ".done").is_file() or Path(tag + ".failure").is_file(),
                    "no unrecorded skips",
                )
                continue
            log = Path(tag + ".log")
            shots = Path(tag + ".shots")
            require(not any(Path(".").glob(tag + ".*")), "preserve earlier attempts")
            try:
                with server(exe, tag, control(plans, arm)) as origin:
                    measure(tag, origin, {"F": fixed})
                    with shots.open("x", encoding="utf8", newline="\n") as out:
                        before, cache = boundary(PORT, fixed.count + fixed.clients)
                        begin = time.perf_counter() - origin
                        print(
                            pack(dict(before=before, cache=cache, begin=begin)),
                            file=out,
                            flush=True,
                        )
                        for index, triplet in enumerate(plan_triplets(block)):
                            meter, other = prompts(block, index)
                            for length in triplet:
                                start = time.perf_counter() - origin
                                pair = observe(meter, other[:length])
                                record = dict(index=index, length=length, start=start, **pair)
                                print(pack(record), file=out, flush=True)
                        end = time.perf_counter() - origin
                        after, _ = boundary(PORT, before.get(TOTALS[0], 0) + 42)
                        print(pack(dict(after=after, end=end)), file=out, flush=True)
                with Path(tag + ".done").open("x", encoding="utf8") as out:
                    print(pack(access(log)), file=out)
            except Exception as exc:
                with Path(tag + ".failure").open("x", encoding="utf8") as out:
                    print(pack(dict(tag=tag, reason=type(exc).__name__)), file=out)
                raise
            print(tag, arm, access(log), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("block", type=int, choices=(1, 2, 3, 4))
    parser.add_argument("--engine-bin", required=True)
    parser.add_argument(
        "--first",
        type=int,
        choices=range(1, 6),
        default=1,
        help="resume at the next unattempted start after reviewing an interruption",
    )
    args = parser.parse_args()
    run(args.block, args.engine_bin, args.first)
