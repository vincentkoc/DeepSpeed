#!/usr/bin/env bash
set -euo pipefail

base=1a13a871b1d83630f6629d8b4883258722381987
patch_digest=f2c756716c50798dd908e82d7665063509f3078a9d7238ef8250ecac974eae67
base_file_digest=26cf3190d4e33105c5d14e4b5795b1e095e85c43110e12752c8c45a453d2ed11
source_file=deepspeed/checkpoint/affine_geometry.py
proof=$(pwd -P)/.perf-proof
baseline="$RUNNER_TEMP/affine-baseline"
candidate="$RUNNER_TEMP/affine-candidate"

test "$(git rev-parse HEAD^)" = "913e51935f14343559425b751bff37a0de751d1b"
test "$(git rev-parse HEAD~4)" = "$base"
test "$(git ls-tree --name-only HEAD:.github/workflows)" = affine-box-proof.yml
test "$(git diff --name-only "$base" HEAD -- deepspeed tests requirements)" = ""
printf '%s  %s\n' "$patch_digest" "$proof/candidate.patch" | sha256sum --check

git worktree add --detach "$baseline" "$base"
git worktree add --detach "$candidate" "$base"
printf '%s  %s\n' "$base_file_digest" "$baseline/$source_file" | sha256sum --check
printf '%s  %s\n' "$base_file_digest" "$candidate/$source_file" | sha256sum --check

python -m venv "$RUNNER_TEMP/affine-venv"
export PATH="$RUNNER_TEMP/affine-venv/bin:$PATH"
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
        tests/unit/checkpoint/test_affine_replica_policy.py >"$log" 2>&1; then
        tail -n 100 "$log"
        exit 1
    fi
    printf '%s test summary\n' "$2"
    tail -n 8 "$log"
    grep -Eq '537 passed.* in ' "$log"
    ! grep -Eq '[0-9]+ skipped|[0-9]+ xfailed|[0-9]+ xpassed' "$log"
)

run_tests "$baseline" before
PYTHONPATH="$baseline" python "$proof/profile_workload.py" --tree "$baseline" --profile

git -C "$candidate" apply --check "$proof/candidate.patch"
git -C "$candidate" apply "$proof/candidate.patch"
test "$(git -C "$candidate" diff --name-only)" = "$source_file"
git -C "$candidate" diff --check
sha256sum "$candidate/$source_file"
run_tests "$candidate" after
python "$proof/driver.py" "$proof/worker.py" "$baseline" "$candidate"
