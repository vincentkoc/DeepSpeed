#!/usr/bin/env bash
set -euo pipefail

base=1a13a871b1d83630f6629d8b4883258722381987
patch_digest=8d5496097a78919f463546807678e2b9a8716528737896914eb77a45c3ac4058
planner=deepspeed/checkpoint/affine_transfer.py
test_file=tests/unit/checkpoint/test_affine_replica_policy.py
proof=$(pwd -P)/.perf-proof
baseline="$RUNNER_TEMP/layout-baseline"
candidate="$RUNNER_TEMP/layout-candidate"

test "$(git rev-parse HEAD^)" = "$base"
test "$(git ls-tree --name-only HEAD:.github/workflows)" = affine-layout-reuse-proof.yml
test "$(git diff --name-only "$base" HEAD -- deepspeed tests requirements)" = ""
printf '%s  %s\n' "$patch_digest" "$proof/candidate.patch" | sha256sum --check

git worktree add --detach "$baseline" "$base"
git worktree add --detach "$candidate" "$base"
for tree in "$baseline" "$candidate"; do
    printf '%s  %s\n' 'ea7fde64f7e77596d0a9486791a2d5556fa6845982d9335b62e633c3913e8399' "$tree/$planner" | sha256sum --check
    printf '%s  %s\n' '7da1cf3d7cfbf50ad53587377dc8f688f1562248d09f30f18ddd5bc4bf92739d' "$tree/$test_file" | sha256sum --check
done

python -m venv "$RUNNER_TEMP/layout-venv"
export PATH="$RUNNER_TEMP/layout-venv/bin:$PATH"
python -m pip install --disable-pip-version-check --only-binary=:all: --no-deps \
    --index-url https://download.pytorch.org/whl/cpu 'torch==2.10.0+cpu'
python -m pip install --disable-pip-version-check --only-binary=:all: --no-deps \
    --index-url https://pypi.org/simple -r "$proof/runtime.txt"
python -m pip check
python -m pip freeze --all
uname -sm
grep -m1 '^model name' /proc/cpuinfo
(
    cd "$baseline"
    python -c 'import platform, torch; from deepspeed.accelerator import get_accelerator; assert platform.python_version() == "3.12.13" and torch.__version__ == "2.10.0+cpu"; assert get_accelerator().device_name() == "cpu" and torch.version.cuda is None and torch.distributed.is_gloo_available(); print(platform.python_version(), torch.__version__, get_accelerator().device_name(), "Gloo")'
)

run_tests() (
    cd "$1"
    log="$RUNNER_TEMP/test-$2.log"
    if ! python -m pytest -p no:cacheprovider --color=no -q --disable-warnings --maxfail=1 \
        --torch_ver 2.10.0+cpu tests/unit/checkpoint/test_affine_transfer_plan.py \
        "$test_file" >"$log" 2>&1; then
        tail -n 100 "$log"
        exit 1
    fi
    printf '%s test summary\n' "$2"
    tail -n 8 "$log"
    grep -Eq "$3 passed.* in " "$log"
    ! grep -Eq '[0-9]+ skipped|[0-9]+ xfailed|[0-9]+ xpassed' "$log"
)

run_tests "$baseline" before 537
PYTHONPATH="$baseline" python "$proof/profile_workload.py" --tree "$baseline" --profile

git -C "$candidate" apply --check "$proof/candidate.patch"
git -C "$candidate" apply "$proof/candidate.patch"
test "$(git -C "$candidate" diff --name-only)" = "$(printf '%s\n%s\n' "$planner" "$test_file")"
git -C "$candidate" diff --check
sha256sum "$candidate/$planner" "$candidate/$test_file"
run_tests "$candidate" after 538
for workload in repeated distinct; do
    python "$proof/driver.py" "$proof/worker.py" "$baseline" "$candidate" "$workload"
done
