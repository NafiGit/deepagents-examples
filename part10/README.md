# Part 10: a gVisor sandbox backend for deepagents

- `gvisor_backend.py`: `GVisorSandbox(BaseSandbox)`. Each `execute()` runs `runsc run` on a fresh OCI bundle:
  read-only rootfs, rw bind of one host dir at /workspace, tmpfs /tmp, `--network=none`, timeout, 100k output cap.
- `make_rootfs.sh DIR`: builds a small Ubuntu rootfs with python3 (debootstrap --download-only + dpkg-deb). About 3 min, 112 MB in our test.
- `01_backend_smoke.py`, `02_three_ways.py`, `03_agent_fake.py`, `04_bench.py`: the runs quoted in the article (logs in ../../logs/part10-*.txt).

Run as root (runsc needs it here):

    export RUNSC=$(command -v runsc) ROOTFS=$PWD/rootfs
    python 01_backend_smoke.py

Tested: deepagents 0.7.42, runsc release-20261123.1, systrap platform, Linux, no KVM, no Docker.
