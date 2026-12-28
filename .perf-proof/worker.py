import argparse
import cProfile
import hashlib
import json
import math
import os
from pathlib import Path
import pstats
import resource
import sys
import time

import deepspeed
import torch
from deepspeed.checkpoint.affine import contiguous_split_map, nest_affine_maps, replicated_map
from deepspeed.checkpoint.affine_transfer import plan_transfers
from deepspeed.checkpoint.zero_affine import zero_storage_affine_map
from deepspeed.runtime.rollout.affine_weight_sync import replicated_layout_map


def model_pairs(different_layouts=False):
    hidden = 4096
    intermediate = 11008
    per_block = {
        "q_proj": ((hidden, hidden), 0),
        "k_proj": ((hidden, hidden), 0),
        "v_proj": ((hidden, hidden), 0),
        "o_proj": ((hidden, hidden), 1),
        "gate_proj": ((intermediate, hidden), 0),
        "up_proj": ((intermediate, hidden), 0),
        "down_proj": ((hidden, intermediate), 1),
        "input_norm": ((hidden,), None),
        "post_attention_norm": ((hidden,), None),
    }
    layout_specs = {
        f"layers.{layer}.{name}.weight": spec
        for layer in range(32)
        for name, spec in per_block.items()
    }
    layout_specs["token_embedding.weight"] = ((32000, hidden), 0)
    layout_specs["final_norm.weight"] = ((hidden,), None)

    ranks = list(range(4))
    replicas = [ranks[:2], ranks[2:]]
    pairs = {}
    for index, (name, (shape, partition_dim)) in enumerate(layout_specs.items()):
        if different_layouts:
            shape = (shape[0] + 4 * index, *shape[1:])
        numel = math.prod(shape)
        zero = zero_storage_affine_map(numel, ranks, (numel + len(ranks) - 1) // len(ranks))
        source = nest_affine_maps(replicated_map(shape, 1), {0: zero})
        if partition_dim is None:
            layout = replicated_map(shape, 2)
        else:
            width = shape[partition_dim] // 2
            layout = contiguous_split_map(shape, [width, width], partition_dim)
        target = replicated_layout_map(layout, replicas)
        pairs[name] = (target, source)
    return pairs, dict(enumerate(ranks))


from inspect import getsourcefile

tree = Path(sys.argv[1]).resolve()
assert Path(deepspeed.__file__).resolve().is_relative_to(tree)
assert Path(getsourcefile(plan_transfers)).resolve().is_relative_to(tree)
torch.set_num_threads(1)
mode = sys.argv[2]
assert mode in ("repeated", "distinct")
pairs, processes = model_pairs(different_layouts=(mode == "distinct"))
if mode == "distinct":
    assert len({source.logical_shape for _, source in pairs.values()}) == len(pairs)
element_size = dict.fromkeys(pairs, torch.empty(0, dtype=torch.bfloat16).element_size())


def run_plan():
    return plan_transfers(pairs,
                          source_processes=processes,
                          target_processes=processes,
                          element_size=element_size)


def processor():
    # /proc/self/stat field 39 is the CPU the process last ran on.
    fields = Path("/proc/self/stat").read_text().rpartition(")")[2].split()
    return int(fields[36])


(assigned_cpu,) = os.sched_getaffinity(0)
assert processor() == assigned_cpu
print(json.dumps({"ready": str(tree), "torch": str(torch.__version__), "cpu": assigned_cpu}), flush=True)

for command in sys.stdin:
    if command.rstrip() == "stop":
        break
    assert command.rstrip() == "trial"
    assert processor() == assigned_cpu
    wall_start = time.perf_counter_ns()
    cpu_start = time.process_time_ns()
    plans = run_plan()
    cpu_ms = (time.process_time_ns() - cpu_start) / 1e6
    wall_ms = (time.perf_counter_ns() - wall_start) / 1e6
    assert processor() == assigned_cpu and os.sched_getaffinity(0) == {assigned_cpu}
    assert len(plans) == len(pairs) == 290
    segments = sum(len(value.segments) for value in plans.values())
    elements = sum(value.moved_elements for value in plans.values())
    assert segments > 0 and elements > 0
    if mode == "repeated":
        assert segments == 3352 and elements == 13215219712
    payload = {name: [value.to_dict(), value.moved_elements, vars(value.statistics)]
               for name, value in plans.items()}
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform != "darwin":
        rss *= 1024
    print(json.dumps({"cpu_ms": cpu_ms, "wall_ms": wall_ms,
                      "digest": digest, "rss_mib": rss / (1024 * 1024), "cpu": assigned_cpu}), flush=True)
