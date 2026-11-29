"""Time the same commands natively and under gVisor (systrap and ptrace).

Two numbers per run:
- wall: total time seen from the host, including sandbox start and teardown,
- inner: time measured inside the workload by python's perf_counter, which
  leaves out sandbox start-up and shows only the syscall/CPU cost.
"""
import os
import statistics
import subprocess
import time

RUNSC = os.environ.get("RUNSC", "runsc")
REPS = int(os.environ.get("REPS", "5"))

WORK = {
    "startup (true)": "true",
    "cpu loop": "python3 -c \"import time;t=time.perf_counter();sum(i*i for i in range(3_000_000));print(time.perf_counter()-t)\"",
    "file I/O": "python3 -c \"import os,time;t=time.perf_counter();\n"
                "for i in range(500):\n"
                "  p=f'/tmp/f{i}';open(p,'w').write('x'*100);os.stat(p);os.remove(p)\n"
                "print(time.perf_counter()-t)\"",
}
MODES = {
    "native": [],
    "systrap": [RUNSC, "--platform=systrap", "--network=none", "--ignore-cgroups", "do", "-quiet"],
    "ptrace": [RUNSC, "--platform=ptrace", "--network=none", "--ignore-cgroups", "do", "-quiet"],
}

results = {}
for wname, cmd in WORK.items():
    for mname, prefix in MODES.items():
        walls, inners = [], []
        for _ in range(REPS):
            t = time.perf_counter()
            p = subprocess.run([*prefix, "/bin/sh", "-c", cmd], capture_output=True, text=True)
            walls.append(time.perf_counter() - t)
            if p.returncode != 0:
                print("FAILED", wname, mname, p.stderr[-300:])
                break
            if p.stdout.strip():
                inners.append(float(p.stdout.strip().splitlines()[-1]))
        w = statistics.median(walls) * 1000
        i = statistics.median(inners) * 1000 if inners else None
        results[(wname, mname)] = (w, i)
        print(f"{wname:15s} {mname:8s} wall_median={w:8.1f} ms  inner_median="
              + (f"{i:8.1f} ms" if i is not None else "     n/a")
              + f"  walls={[round(x * 1000) for x in walls]}")
print(f"reps={REPS}, nproc={os.cpu_count()}")
