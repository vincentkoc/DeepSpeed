import json
import os
from pathlib import Path
import select
import statistics
import subprocess
import sys

script = Path(sys.argv[1]).read_text()
trees = [Path(path).resolve() for path in sys.argv[2:4]]
mode = sys.argv[4]
assert mode in ("repeated", "distinct")
assert len(trees) == 2
available = sorted(os.sched_getaffinity(0))
selected_cpu = available[-1]
os.sched_setaffinity(0, {selected_cpu})
assert os.sched_getaffinity(0) == {selected_cpu}
trial_count = 11
cold_pairs = 2
print(json.dumps({"workload": mode, "original_affinity": available, "pinned_cpu": selected_cpu,
                  "paired_trials": trial_count, "included_cold_pairs": cold_pairs}), flush=True)
workers = []
results = [[], []]
error_count = 0

def receive(proc, timeout):
    ready, _, _ = select.select([proc.stdout], [], [], timeout)
    if not ready:
        raise TimeoutError(f"worker {proc.pid} emitted no result in {timeout}s")
    row = proc.stdout.readline()
    if not row:
        raise RuntimeError(f"worker {proc.pid} closed output: status {proc.poll()}")
    return json.loads(row)

try:
    for tree in trees:
        worker = subprocess.Popen([sys.executable, "-c", script, str(tree), mode], cwd=tree,
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  bufsize=1, text=True)
        workers.append(worker)
    assert [receive(proc, 90) for proc in workers] == [
        {"ready": str(tree), "torch": "2.10.0+cpu", "cpu": selected_cpu} for tree in trees
    ]
    for index in range(trial_count):
        for side in (range(2) if index % 2 == 0 else reversed(range(2))):
            worker = workers[side]
            worker.stdin.write("trial\n")
            worker.stdin.flush()
            row = receive(worker, 30)
            assert row["cpu"] == selected_cpu
            row["phase"] = "cold" if index < cold_pairs else "resident"
            results[side].append(row)
    assert len({row["digest"] for variants in results for row in variants}) == 1
except (AssertionError, BrokenPipeError, OSError, RuntimeError, ValueError):
    error_count += 1
    raise
finally:
    for worker in workers:
        if worker.poll() is None:
            try:
                worker.stdin.write("stop\n")
                worker.stdin.flush()
            except BrokenPipeError:
                pass
        try:
            worker.wait(timeout=10)
        except subprocess.TimeoutExpired:
            worker.terminate()
            worker.wait(timeout=10)
    error_count += sum(worker.returncode != 0 for worker in workers)
    print(json.dumps({"workload": mode, "trials": results, "errors": error_count}), flush=True)
    assert error_count == 0

for label, variants in zip(["before", "after"], results):
    summary = {"trials": len(variants)}
    for key in ("cpu_ms", "wall_ms", "rss_mib"):
        samples = [row[key] for row in variants]
        summary[key] = [statistics.median(samples), min(samples), max(samples)]
    print(mode + " " + label + " " + json.dumps(summary))
