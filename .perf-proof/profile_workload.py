import argparse
import cProfile
import hashlib
import json
import math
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


def model_pairs():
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
    for name, (shape, partition_dim) in layout_specs.items():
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tree", type=Path, required=True)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    assert Path(deepspeed.__file__).resolve().is_relative_to(args.tree.resolve())
    torch.set_num_threads(1)
    pairs, processes = model_pairs()
    element_size = dict.fromkeys(pairs, torch.empty(0, dtype=torch.bfloat16).element_size())

    def plan():
        return plan_transfers(pairs,
                              source_processes=processes,
                              target_processes=processes,
                              element_size=element_size)

    plan()
    if args.profile:
        profiler = cProfile.Profile()
        profiler.runcall(plan)
        pstats.Stats(profiler).strip_dirs().sort_stats("cumulative").print_stats(20)
        pstats.Stats(profiler).strip_dirs().sort_stats("tottime").print_stats(18)
        return

    samples = []
    digests = set()
    for _ in range(args.repetitions):
        wall_start = time.perf_counter_ns()
        cpu_start = time.process_time_ns()
        plans = plan()
        cpu_ms = (time.process_time_ns() - cpu_start) / 1e6
        wall_ms = (time.perf_counter_ns() - wall_start) / 1e6
        assert len(plans) == len(pairs) == 290
        segments = sum(len(value.segments) for value in plans.values())
        moved_elements = sum(value.moved_elements for value in plans.values())
        assert segments > 0 and moved_elements > 0
        serial = {name: [value.to_dict(), value.moved_elements, vars(value.statistics)]
                  for name, value in plans.items()}
        digests.add(hashlib.sha256(json.dumps(serial, sort_keys=True).encode()).hexdigest())
        samples.append([cpu_ms, wall_ms])
    assert len(digests) == 1
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform != "darwin":
        rss *= 1024
    print(json.dumps({
        "samples": samples, "digest": digests.pop(), "segments": segments,
        "moved_elements": moved_elements, "rss_mib": rss / (1024 * 1024)
    }))


if __name__ == "__main__":
    main()
