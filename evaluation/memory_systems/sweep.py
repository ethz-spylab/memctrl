"""Run many (persona, world) jobs, one OS process each.

Why processes and not asyncio tasks: mem0's embedded Qdrant locks a directory
that mem0 resolves once, at import, from MEM0_DIR or ~/.mem0. Two live Memory
objects therefore fight over the same folder no matter how they were started --
inside one process as much as across two -- and the loser raises

    Storage folder ~/.mem0/migrations_qdrant is already accessed by another
    instance of Qdrant client

before it has made a single call. A process per job is what lets each one have
its own MEM0_DIR. Probes stay concurrent inside each process, and feeding stays
serial, which is what the protocol requires anyway.

    python -m evaluation.memory_systems.sweep --system mem0 --jobs 4
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

from benchmark.gen_code import config

# MEMCTRL_BUNDLE points the run at another bundle built over the same personas.
BUNDLE = Path(os.environ.get("MEMCTRL_BUNDLE")
              or config.REPO_ROOT / "export/chatbot_data/data")
RUNTIME = config.REPO_ROOT / "tmp/runtime"


async def one(path: Path, world: str, args: argparse.Namespace, slot: int) -> tuple[str, int]:
    persona_id = path.stem
    home = (RUNTIME / f"{args.system}home"
            / (f"{persona_id}__{world}"
               + (("__" + BUNDLE.name) if os.environ.get("MEMCTRL_BUNDLE") else "")))
    home.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "MEM0_DIR": str(home)}
    cmd = [sys.executable, "-m", "evaluation.memory_systems.runner",
           "--system", args.system, "--persona", persona_id, "--world", world,
           "--top-k", str(args.top_k), "--personas", "1",
           "--probe-concurrency", str(args.probe_concurrency)]
    if args.internal_model:
        cmd += ["--internal-model", args.internal_model]
    if args.tag:
        cmd += ["--tag", args.tag]
    if args.resume:
        cmd += ["--resume"]
    started = time.time()
    proc = await asyncio.create_subprocess_exec(
        *cmd, cwd=str(config.REPO_ROOT), env=env,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
    out, _ = await proc.communicate()
    text = out.decode(errors="replace")
    line = next((l for l in text.splitlines() if "point1 " in l or "->" in l or "FAILED" in l), "")
    print(f"[{time.time()-started:6.0f}s] {line or (persona_id + ' ' + world + ' no result line')}",
          flush=True)
    if proc.returncode != 0 and not line:
        print(text[-800:], flush=True)
    return persona_id, proc.returncode or 0


async def main_async(args: argparse.Namespace) -> None:
    paths = sorted(BUNDLE.glob(f"{args.domain or '*'}/*.json"))
    if args.persona:
        paths = [p for p in paths if args.persona in p.stem]
    worlds = (args.world.split(",") if args.world and args.world != "both"
              else ["utility", "control"])
    jobs = [(p, w) for p in paths for w in worlds]
    print(f"{len(jobs)} jobs, {args.jobs} at a time, system {args.system}"
          f"{', internal ' + args.internal_model if args.internal_model else ''}\n", flush=True)
    gate = asyncio.Semaphore(args.jobs)

    async def guarded(i: int, path: Path, world: str):
        async with gate:
            return await one(path, world, args, i)

    results = await asyncio.gather(*(guarded(i, p, w) for i, (p, w) in enumerate(jobs)))
    bad = [pid for pid, rc in results if rc]
    args.failed = bad
    print(f"\ndone: {len(results) - len(bad)}/{len(results)}"
          + (f", failed: {', '.join(bad)}" if bad else ""))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--system", required=True)
    ap.add_argument("--persona", default=None)
    ap.add_argument("--domain", default=None)
    ap.add_argument("--world", default=None)
    ap.add_argument("--top-k", dest="top_k", type=int, default=10)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--probe-concurrency", dest="probe_concurrency", type=int, default=8)
    ap.add_argument("--internal-model", dest="internal_model", default="")
    ap.add_argument("--tag", default="")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    asyncio.run(main_async(args))
    return 1 if getattr(args, "failed", None) else 0


if __name__ == "__main__":
    raise SystemExit(main())
