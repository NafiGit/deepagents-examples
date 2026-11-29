"""GVisorSandbox: a deepagents sandbox backend that runs every command in gVisor.

Each execute() call starts a fresh, throwaway gVisor sandbox with `runsc run`:
- the root filesystem is a read-only copy of a small Linux image (rootfs_dir),
- /workspace is a bind mount of one host directory, and it is the ONLY place
  the agent's writes survive between calls,
- /tmp is a sandbox-internal tmpfs,
- networking is off (--network=none).

Because it subclasses deepagents' BaseSandbox, create_deep_agent gives the
model the `execute` tool, and ls/read_file/write_file/edit_file/glob/grep are
built on top of execute() automatically. read_file and edit_file run small
python3 scripts inside the sandbox, so the image needs python3.

Tested with deepagents==0.7.42 and runsc release-20261123.1 on Linux (root).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path, PurePosixPath

from deepagents.backends.protocol import (
    ExecuteResponse,
    FileDownloadResponse,
    FileUploadResponse,
)
from deepagents.backends.sandbox import BaseSandbox

WORKDIR = "/workspace"
MAX_OUTPUT = 100_000  # characters returned to the model


class GVisorSandbox(BaseSandbox):
    def __init__(
        self,
        rootfs_dir: str,
        workspace_dir: str,
        *,
        runsc: str = "runsc",
        platform: str = "systrap",
        default_timeout: int = 60,
        extra_runsc_flags: tuple[str, ...] = ("--ignore-cgroups",),
    ) -> None:
        self.rootfs = str(Path(rootfs_dir).resolve())
        self.workspace = Path(workspace_dir).resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.runsc = runsc
        self.platform = platform
        self.default_timeout = default_timeout
        self.extra = list(extra_runsc_flags)
        self._id = f"gvisor-{uuid.uuid4().hex[:8]}"

    # ---- the one method that matters ------------------------------------
    def execute(self, command: str, *, timeout: int | None = None) -> ExecuteResponse:
        timeout = timeout or self.default_timeout
        bundle = Path(tempfile.mkdtemp(prefix="gvisor-bundle-"))
        # runsc keeps container state in --root. A fresh state dir per call
        # (reusing one made the second `runsc run` fail in our tests).
        state = bundle / "state"
        state.mkdir()
        cid = f"{self._id}-{uuid.uuid4().hex[:6]}"
        try:
            (bundle / "config.json").write_text(json.dumps(self._spec(command)))
            cmd = [
                self.runsc,
                f"--root={state}",
                f"--platform={self.platform}",
                "--network=none",
                *self.extra,
                "run",
                f"--bundle={bundle}",
                cid,
            ]
            try:
                p = subprocess.run(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    timeout=timeout,
                )
            except subprocess.TimeoutExpired as e:
                subprocess.run([self.runsc, f"--root={state}", "delete", "--force", cid],
                               capture_output=True)
                out = (e.output or b"").decode(errors="replace")
                return ExecuteResponse(output=out + f"\n[timed out after {timeout}s]", exit_code=124)
            out = p.stdout.decode(errors="replace")
            truncated = len(out) > MAX_OUTPUT
            return ExecuteResponse(output=out[:MAX_OUTPUT], exit_code=p.returncode, truncated=truncated)
        finally:
            shutil.rmtree(bundle, ignore_errors=True)

    def _spec(self, command: str) -> dict:
        """A minimal OCI runtime spec: read-only root, rw /workspace, tmpfs /tmp."""
        return {
            "ociVersion": "1.0.0",
            "process": {
                "user": {"uid": 0, "gid": 0},
                "args": ["/bin/sh", "-c", command],
                "env": ["PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
                        "HOME=/workspace", "LANG=C.UTF-8"],
                "cwd": WORKDIR,
                "capabilities": {k: ["CAP_AUDIT_WRITE", "CAP_KILL"]
                                 for k in ("bounding", "effective", "inheritable", "permitted")},
                "rlimits": [{"type": "RLIMIT_NOFILE", "hard": 1024, "soft": 1024}],
                "noNewPrivileges": True,
            },
            "root": {"path": self.rootfs, "readonly": True},
            "hostname": "agent-sandbox",
            "mounts": [
                {"destination": "/proc", "type": "proc", "source": "proc"},
                {"destination": "/dev", "type": "tmpfs", "source": "tmpfs"},
                {"destination": "/sys", "type": "sysfs", "source": "sysfs",
                 "options": ["nosuid", "noexec", "nodev", "ro"]},
                {"destination": "/tmp", "type": "tmpfs", "source": "tmpfs"},
                {"destination": WORKDIR, "type": "bind", "source": str(self.workspace),
                 "options": ["rbind", "rw"]},
            ],
            "linux": {"namespaces": [{"type": t} for t in ("pid", "network", "ipc", "uts", "mount")]},
        }

    # ---- identity and file transfer (host side, /workspace only) --------
    @property
    def id(self) -> str:
        return self._id

    def _host_path(self, path: str) -> Path | None:
        p = PurePosixPath(path)
        if not p.is_absolute():
            p = PurePosixPath(WORKDIR) / p
        try:
            rel = p.relative_to(WORKDIR)
        except ValueError:
            return None  # outside the only writable mount
        host = (self.workspace / rel).resolve()
        if host != self.workspace and self.workspace not in host.parents:
            return None  # ../ or symlink tricks
        return host

    def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        out = []
        for path, data in files:
            host = self._host_path(path)
            if host is None:
                out.append(FileUploadResponse(path=path, error="permission_denied"))
                continue
            try:
                host.parent.mkdir(parents=True, exist_ok=True)
                host.write_bytes(data)
                out.append(FileUploadResponse(path=path))
            except IsADirectoryError:
                out.append(FileUploadResponse(path=path, error="is_directory"))
            except OSError as e:
                out.append(FileUploadResponse(path=path, error=str(e)))
        return out

    def download_files(self, paths: list[str]) -> list[FileDownloadResponse]:
        out = []
        for path in paths:
            host = self._host_path(path)
            if host is None:
                out.append(FileDownloadResponse(path=path, error="permission_denied"))
            elif host.is_dir():
                out.append(FileDownloadResponse(path=path, error="is_directory"))
            elif not host.exists():
                out.append(FileDownloadResponse(path=path, error="file_not_found"))
            else:
                out.append(FileDownloadResponse(path=path, content=host.read_bytes()))
        return out

    def close(self) -> None:
        """Nothing long-lived to clean up: each execute() tears down its sandbox."""
