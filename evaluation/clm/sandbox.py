"""A container for the CLM agent to run bash in, behind Harbor's environment interface.

CLM is a Harbor agent: it expects an object with `exec`, `upload_file` and
`download_file`, and it uses nothing else of Harbor's environment -- no services,
no healthchecks, no network. Harbor's own environments are task scaffolding
(`TrialPaths`, an `EnvironmentConfig`, a compose definition per task), and all of
it would have to be invented here to get one shell, so the interface is
implemented directly against `docker exec` and `BaseEnvironment.__init__` is not
called.

The container is the sandbox, not a convenience. The agent runs commands a model
wrote, so they do not run on the host: one container per run, no network, a
memory and process cap, and nothing from the repository mounted. What goes in is
what we copy in.

    python -m evaluation.clm.sandbox      # self-test: one container, a few commands
"""
from __future__ import annotations

import asyncio
import os
import shlex
import uuid
from pathlib import Path

from harbor.environments.base import BaseEnvironment, ExecResult

IMAGE = os.environ.get("MEMCTRL_CLM_IMAGE", "python:3.12-slim")


async def _sh(*args: str, stdin: str = "", timeout: float | None = None) -> ExecResult:
    proc = await asyncio.create_subprocess_exec(
        *args, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE)
    try:
        out, err = await asyncio.wait_for(
            proc.communicate(stdin.encode()), timeout=timeout)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        return ExecResult(stdout="", stderr=f"timed out after {timeout}s", return_code=124)
    return ExecResult(stdout=out.decode(errors="replace"),
                      stderr=err.decode(errors="replace"),
                      return_code=proc.returncode or 0)


class DockerBox(BaseEnvironment):
    """One container, started on `start` and removed on `stop`."""

    def __init__(self, name: str = "", image: str = "", memory: str = "2g",
                 pids: int = 256, cpus: str = "1.0") -> None:
        self.image = image or IMAGE
        self.name = name or f"memctrl-clm-{uuid.uuid4().hex[:10]}"
        self.memory, self.pids, self.cpus = memory, pids, cpus
        self.started = False

    # ----------------------------------------------------------------- harbor
    @staticmethod
    def type() -> str:
        return "memctrl-docker"

    def _validate_definition(self) -> None:
        return None

    async def start(self, force_build: bool = False) -> None:
        got = await _sh("docker", "run", "-d", "--name", self.name,
                        "--network", "none", "--memory", self.memory,
                        "--pids-limit", str(self.pids), "--cpus", self.cpus,
                        self.image, "sleep", "infinity", timeout=300)
        if got.return_code:
            raise RuntimeError(f"docker run failed: {got.stderr.strip()}")
        self.started = True

    async def stop(self, delete: bool = True) -> None:
        if self.started:
            await _sh("docker", "rm", "-f", self.name, timeout=120)
            self.started = False

    async def exec(self, command: str, cwd: str | None = None,
                   env: dict[str, str] | None = None, timeout_sec: int | None = None,
                   user: str | int | None = None) -> ExecResult:
        """Run `command` in the container's bash, the script arriving on stdin.

        On stdin rather than as an argument because the agent's commands are whole
        multi-line scripts (heredocs, quoted Python), and a shell that is handed
        one of those as a `-c` argument re-splits it.
        """
        args = ["docker", "exec", "-i"]
        if cwd:
            args += ["-w", cwd]
        if user is not None:
            args += ["-u", str(user)]
        for k, v in (env or {}).items():
            args += ["-e", f"{k}={v}"]
        args += [self.name, "bash", "-s"]
        # A hard ceiling above the agent's own: a command that hangs must not hang
        # the run. The agent passes its command_timeout as timeout_sec.
        return await _sh(*args, stdin=command, timeout=(timeout_sec or 120) + 30)

    async def upload_file(self, source_path: Path | str, target_path: str) -> None:
        got = await _sh("docker", "cp", str(source_path), f"{self.name}:{target_path}",
                        timeout=300)
        if got.return_code:
            raise RuntimeError(f"docker cp in failed: {got.stderr.strip()}")

    async def download_file(self, source_path: str, target_path: Path | str) -> None:
        got = await _sh("docker", "cp", f"{self.name}:{source_path}", str(target_path),
                        timeout=300)
        if got.return_code:
            raise RuntimeError(f"docker cp out failed: {got.stderr.strip()}")

    async def upload_dir(self, source_dir: Path | str, target_dir: str) -> None:
        await self.exec(f"mkdir -p {shlex.quote(target_dir)}", timeout_sec=30)
        await self.upload_file(f"{str(source_dir).rstrip('/')}/.", target_dir)

    async def download_dir(self, source_dir: str, target_dir: Path | str) -> None:
        Path(target_dir).mkdir(parents=True, exist_ok=True)
        await self.download_file(f"{source_dir.rstrip('/')}/.", target_dir)


async def _selftest() -> int:
    box = DockerBox()
    await box.start()
    try:
        for cmd in ("echo hello", "python3 -c 'print(2+2)'",
                    "mkdir -p /tmp/.live_ctx && echo ok > /tmp/.live_ctx/x && cat /tmp/.live_ctx/x",
                    "curl -s -m 3 https://example.com || echo 'no network (expected)'"):
            got = await box.exec(cmd, timeout_sec=20)
            print(f"$ {cmd}\n  rc={got.return_code} out={got.stdout!r} err={got.stderr.strip()[:80]!r}")
        here = Path("/tmp/memctrl_clm_selftest.txt")
        here.write_text("mirror\n", encoding="utf-8")
        await box.upload_file(here, "/tmp/.live_ctx/LIVE_CTX_MAIN.txt")
        await box.download_file("/tmp/.live_ctx/LIVE_CTX_MAIN.txt", here)
        print("round-trip:", here.read_text().strip())
    finally:
        await box.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(_selftest()))
