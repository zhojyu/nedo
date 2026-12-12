# NeDO Unified Command Center (T3 Code + Gemini 4 Neon)
set shell := ["bash", "-euo", "pipefail", "-c"]

py := ".venv/bin/python"
ruff := ".venv/bin/ruff"
ty := ".venv/bin/ty"
pytest := ".venv/bin/pytest"

# List available recipes
default:
    @just --list

# Install repo git hooks (guards git commits / T3 worktrees; jj users enforce exam lock via `just verify-diff`)
install-hooks:
    chmod +x scripts/hooks/pre-commit
    git config core.hooksPath scripts/hooks
    @echo "[hooks] installed core.hooksPath=scripts/hooks (note: jj skips git pre-commit hooks; run 'just verify-diff' before bookmarking/syncing)"

# Fast local pre-flight check (lint + typecheck + eval-v2 exam lock + CPU tests)
check-fast:
    {{ruff}} check src tests examples scripts/cluster/submit.py scripts/research/log_exp.py
    {{ty}} check
    {{py}} .auto/eval_lock.py --verify
    {{pytest}} -q -m cpu tests/test_cluster_submit.py tests/test_config_and_specs.py tests/test_profiling.py tests/test_manifest_and_lineage.py tests/test_generalist_tyro_config.py tests/test_physics_invariants_hypothesis.py

# Run CPU-only unit tests (no CUDA GPU required)
test-cpu:
    {{pytest}} -q -m cpu

# Run fast test suite (excludes >15s end-to-end / reference-generation tests)
test-fast:
    {{pytest}} -q -m "not slow"

# Full verification suite (.auto/checks.sh: lint, ty, SHA256 exam lock, FD & canary suites)
check:
    bash .auto/checks.sh

# Pre-merge audit: confirm zero diff in locked exam paths vs base (jj or git) + run check-fast
verify-diff base="main":
    @if command -v jj >/dev/null 2>&1 && jj --no-pager root >/dev/null 2>&1; then \
        TOUCHED="$(jj --no-pager diff --from "fork_point({{base}} | @)" --to "@" --name-only src/nedo/eval src/nedo/bench_v2 .auto/eval_v2_lock.sha256 || true)"; \
    else \
        TOUCHED="$( { git diff --name-only {{base}}...HEAD -- src/nedo/eval/ src/nedo/bench_v2/ .auto/eval_v2_lock.sha256; git diff --name-only HEAD -- src/nedo/eval/ src/nedo/bench_v2/ .auto/eval_v2_lock.sha256; } | sort -u || true )"; \
    fi; \
    if [ -n "$TOUCHED" ]; then \
        echo "[verify-diff] FAIL: locked evaluation files modified vs {{base}}:" >&2; \
        echo "$TOUCHED" >&2; \
        exit 1; \
    fi; \
    echo "[verify-diff] PASS: zero edits to locked exam paths vs {{base}}"
    just check-fast

# Live 3-node GPU status + active NFS lane leases
status:
    {{py}} scripts/cluster/submit.py status

# Push jj revset or git ref to immutable NFS checkout (/data/shared/checkouts/<sha>)
sync ref="HEAD":
    {{py}} scripts/cluster/submit.py sync --ref {{ref}}

# Launch 4-GPU DDP training on an atomically locked lane (default: auto)
train name lane="auto" *args="":
    {{py}} scripts/cluster/submit.py train --name {{name}} --lane {{lane}} -- {{args}}

# Cleanly kill remote DDP process group by lane and release NFS lock
kill-lane lane:
    {{py}} scripts/cluster/submit.py kill --lane {{lane}}

# Cleanly kill remote DDP process group by run name and release NFS lock
kill-run name:
    {{py}} scripts/cluster/submit.py kill --name {{name}}

# Stage 1 Scout: fast 60-90s cluster benchmark gate across 6 eval GPUs
scout name ckpt:
    {{py}} scripts/cluster/submit.py bench --name {{name}} --profile fast --ckpt {{ckpt}}

# Stage 2 Full Gate: standard protocol A+B + K-scaling benchmark across 6 eval GPUs
gate name ckpt:
    {{py}} scripts/cluster/submit.py bench --name {{name}} --profile standard --ckpt {{ckpt}}

# Generic cluster benchmark wrapper
bench name ckpt="" profile="standard":
    @if [ -n "{{ckpt}}" ]; then \
        {{py}} scripts/cluster/submit.py bench --name {{name}} --profile {{profile}} --ckpt {{ckpt}}; \
    else \
        {{py}} scripts/cluster/submit.py bench --name {{name}} --profile {{profile}}; \
    fi

# Query research/EXPERIMENTS.jsonl via DuckDB SQL
query sql:
    duckdb -c "{{sql}}"

# Print Keep/Discard experiment leaderboard from research/EXPERIMENTS.jsonl
leaderboard:
    duckdb -c "SELECT ts, exp_id, decision, sha, lane, dev_gm, holdout_gm, p50_ms, note FROM read_json_auto('research/EXPERIMENTS.jsonl') ORDER BY ts DESC LIMIT 20;"

# Query cluster unified benchmark ledger directly over SSH via DuckDB
cluster-ledger:
    ssh -o ConnectTimeout=10 gpu-130 'cat /data/shared/runs/unified/ledger.jsonl 2>/dev/null || true' | duckdb -c "SELECT ts, name, git_sha, profile, stage1_pass, tier0_pass, ipc_zero_pen_pass, non_freeze_pass, n_violations, wall_s FROM read_json_auto('/dev/stdin') ORDER BY ts DESC LIMIT 20;"

# Append a structured experiment row via script (supports local or /data/... summary JSON)
log-exp *args:
    {{py}} scripts/research/log_exp.py {{args}}

# Create an isolated jj workspace sharing the main .venv (zero duplicate 6GB venv)
ws-new name rev="main":
    @mkdir -p "$HOME/.t3/worktrees/nedo"
    @WS="$HOME/.t3/worktrees/nedo/{{name}}"; \
    MAIN_ROOT="$(dirname "$(jj --no-pager git root)")"; \
    jj --no-pager workspace add "$WS" --name "{{name}}" -r "{{rev}}" && \
    ln -sfn "$MAIN_ROOT/.venv" "$WS/.venv" && \
    echo "[jj-ws] ready at $WS (workspace={{name}}, rev={{rev}}, shared .venv)"

# Remove an isolated jj workspace and forget it in jj
ws-rm name:
    @WS="$HOME/.t3/worktrees/nedo/{{name}}"; \
    jj --no-pager workspace remove "{{name}}" 2>/dev/null || (jj --no-pager workspace forget "{{name}}" 2>/dev/null || true; rm -rf "$WS"); \
    echo "[jj-ws] removed workspace {{name}} ($WS)"

# Show colocated jj workspaces, bookmarks, recent log, and T3 git worktrees
vcs-status:
    @if command -v jj >/dev/null 2>&1 && jj --no-pager root >/dev/null 2>&1; then \
        echo "=== jj workspaces ==="; jj --no-pager workspace list; \
        echo "=== jj bookmarks ==="; jj --no-pager bookmark list; \
        echo "=== jj log (top 8) ==="; jj --no-pager log -n 8; \
    fi
    @echo "=== git worktrees ==="
    @git worktree list 2>/dev/null || true

# Prune stale git worktrees and show current jj/git state
clean-vcs:
    @git worktree prune 2>/dev/null || true
    just vcs-status

# Legacy Git fallback: create an isolated CLI git worktree sharing the main .venv
worktree-new name base="HEAD":
    @mkdir -p "$HOME/.t3/worktrees/nedo"
    @WT="$HOME/.t3/worktrees/nedo/{{name}}"; \
    git worktree add -b "exp/{{name}}" "$WT" {{base}} && \
    ln -sfn "$(pwd)/.venv" "$WT/.venv" && \
    echo "[worktree] ready at $WT (branch exp/{{name}}, shared .venv)"

# Legacy Git fallback: remove an isolated CLI git worktree and its exp/ branch
worktree-rm name:
    @WT="$HOME/.t3/worktrees/nedo/{{name}}"; \
    git worktree remove --force "$WT" 2>/dev/null || rm -rf "$WT"; \
    git worktree prune; \
    git branch -D "exp/{{name}}" 2>/dev/null || true; \
    echo "[worktree] removed $WT and branch exp/{{name}}"

# Alias for clean-vcs (backwards compatible)
clean-git:
    just clean-vcs
