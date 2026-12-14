#!/usr/bin/env bash
# Round-6 (r6) pilot probe (CPU VM; no GCS, never stops the VM):
#   1. Single-world WP-B paired branch cost + aFirstMatchesRollout (RecurrentStateTable parity:
#      atol=0.0 CPU / 1e-6 CUDA across actor_h, task_critic_h, cost_*_h, AND Option C1 causal
#      W=16 episodic ring buffers [episodic_buf/valid, task_critic_episodic_buf/valid];
#      36,257 B ~ 35.4 KiB/camp [~7.75 MiB @ 16x14] for C1 W=16 vs 3,457 B/camp for A1 W=0)
#      across off / uniform / adaptive runs in parallel (shared_a optimization, verifying
#      byte-identical rollouts across all 3 runs);
#   2. Transport benchmark & parity probe: transport="binary-v1" (0x414E5436 slab) vs
#      transport="json" verifying byte-exact float32 observation parity (Gate 1 baseline:
#      0.0 float32 diff, 11.92x smaller JSON headers, 5.12x faster decode).
#
# Never touches sealed confirmation worlds (3000-3059) or reserved Gate (d) worlds (90154-90159).
#
# Required env (unless DRY_RUN=1):
#   SHA=<code commit> CKPT=<composed r6 checkpoint path>
# Optional env:
#   WORLD (91500) TURNS (16) RATE (0.1) FLOOR (0.025) HORIZON (3) CONTINUATION (actor)
#   EPISODIC_WINDOW (16; set 0 for Option A1 ablation)
#   OPENING_PROFILE (AnnualLandFoodOpeningConfig) TRANSPORT (binary-v1) OUT PY BRIDGE
#   DRY_RUN (0)
#
# Launch (detached):
#   SHA=<sha> CKPT=<ckpt> setsid nohup bash ops/r6/pilot/branch_cost_probe.sh \
#     > $HOME/r6/branch-cost.out 2>&1 < /dev/null &
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../scaleout/lib.sh
. "$here/../scaleout/lib.sh"
STAGE_NAME=r6-branch-probe

DRY_RUN="${DRY_RUN:-0}"
SHA="${SHA:-}"
CKPT="${CKPT:-}"
if [ "$DRY_RUN" != "1" ]; then
  : "${SHA:?export SHA=<code commit>}"
  : "${CKPT:?export CKPT=<input r6 checkpoint path>}"
else
  SHA="${SHA:-dryrun0}"
  CKPT="${CKPT:-/dev/null}"
fi

WORLD="${WORLD:-91500}"
TURNS="${TURNS:-16}"
RATE="${RATE:-0.1}"
FLOOR="${FLOOR:-0.025}"
HORIZON="${HORIZON:-3}"
CONTINUATION="${CONTINUATION:-actor}"
EPISODIC_WINDOW="${EPISODIC_WINDOW:-16}"
OPENING_PROFILE="${OPENING_PROFILE:-$R6_OPENING_PROFILE}"
TRANSPORT="${TRANSPORT:-$R6_TRANSPORT}"
PLAYERS="${PLAYERS:-16}"
WIDTH="${WIDTH:-128}"
HEIGHT="${HEIGHT:-64}"
SEPARATION="${SEPARATION:-9}"
CODE="${CODE:-$(cd "$here/../../.." && pwd)}"
PY="${PY:-$HOME/m9-bench/venv/bin/python}"
BRIDGE="${BRIDGE:-$CODE/integration/bin/model9/Anthropocene.Model9Bridge.dll}"
OUT="${OUT:-$HOME/r6/branch-cost/${SHA:0:7}-w${WORLD}-t${TURNS}-r${RATE}-w${EPISODIC_WINDOW}}"

# Fail-closed world, episodic-window & transport guards (sealed 3000-3059 and reserved 90154-90159 refused).
case "$WORLD" in
  ''|*[!0-9]*) die "WORLD must be a non-negative integer, got '$WORLD'" ;;
esac
case "$EPISODIC_WINDOW" in
  ''|*[!0-9]*) die "EPISODIC_WINDOW must be a non-negative integer, got '$EPISODIC_WINDOW'" ;;
esac
guard_sealed_seeds "$WORLD"
guard_reserved_seeds "$WORLD"
r6_validate_transport "$TRANSPORT"

export PYTHONPATH="$CODE/src" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export ANTHROPOCENE_DOTNET="${ANTHROPOCENE_DOTNET:-/usr/bin/dotnet}"
export ANTHROPOCENE_MODEL9_BRIDGE="$BRIDGE"
export R6_CONTRACT_VERSION R6_RESUME_CONTINUATION R6_BINARY_SLAB_MAGIC

if [ "$DRY_RUN" = "1" ]; then
  log "[DRY_RUN] probe sha=$SHA world=$WORLD turns=$TURNS rate=$RATE floor=$FLOOR horizon=$HORIZON continuation=$CONTINUATION episodic_window=$EPISODIC_WINDOW profile=$OPENING_PROFILE transport=$TRANSPORT magic=$R6_BINARY_SLAB_MAGIC resumeContinuation=$R6_RESUME_CONTINUATION out=$OUT"
  log "[DRY_RUN] would run WP-B off/uniform/adaptive (shared_a + aFirstMatchesRollout h_t & episodic ring-buffer parity) and binary-v1 vs json float32 parity probe"
  exit 0
fi

require_file "$CKPT" "input r6 checkpoint"
require_file "$PY" "venv python"
require_file "$BRIDGE" "Model9Bridge v14 assembly"
if [ -n "${BRIDGE_SHA256:-}" ]; then
  [ "$(sha256_of "$BRIDGE")" = "$BRIDGE_SHA256" ] \
    || die "bridge $BRIDGE sha256 differs from pinned BRIDGE_SHA256"
fi

mkdir -p "$OUT"
LOG_FILE="$OUT/probe.log"
TIMER=""
[ -x /usr/bin/time ] && TIMER="/usr/bin/time -v"

world_flags=(
  --worlds "$WORLD"
  --turns "$TURNS"
  --opening-profile "$OPENING_PROFILE"
  --transport "$TRANSPORT"
  --episodic-window "$EPISODIC_WINDOW"
  --cost-episodic-window 0
  --resume-continuation "$R6_RESUME_CONTINUATION"
  --persist-recurrent-state-table
  --players "$PLAYERS"
  --width "$WIDTH"
  --height "$HEIGHT"
  --separation "$SEPARATION"
)

declare -A extra=(
  [off]=""
  [uniform]="--branch-select uniform --branch-rate $RATE --branch-horizon $HORIZON --branch-continuation $CONTINUATION --shared-a"
  [adaptive]="--branch-select adaptive --branch-rate $RATE --branch-floor $FLOOR --branch-horizon $HORIZON --branch-continuation $CONTINUATION --shared-a"
)

log "probe sha=$SHA world=$WORLD turns=$TURNS rate=$RATE floor=$FLOOR horizon=$HORIZON continuation=$CONTINUATION episodic_window=$EPISODIC_WINDOW transport=$TRANSPORT out=$OUT"

# Part 1: Parallel WP-B paired branch cost + aFirstMatchesRollout (h_t parity) ------------
pids=()
for run in off uniform adaptive; do
  mkdir -p "$OUT/$run"
  # shellcheck disable=SC2086
  (
    start=$(date +%s.%N)
    rc=0
    cd "$CODE" && nice -n 10 $TIMER "$PY" -m anthropocene_rl.r6.r6_training collect \
      --checkpoint "$CKPT" "${world_flags[@]}" ${extra[$run]} \
      --out "$OUT/$run/rollout.pt" \
      > "$OUT/$run/collect.log" 2>&1 < /dev/null || rc=$?
    echo "{\"rc\": $rc, \"seconds\": $(awk -v a="$start" -v b="$(date +%s.%N)" 'BEGIN{print b - a}')}" \
      > "$OUT/$run/wall.json"
    exit "$rc"
  ) &
  pids+=($!)
done

failed=0
for pid in "${pids[@]}"; do
  wait "$pid" || failed=1
done

for run in uniform adaptive; do
  if [ -f "$OUT/$run/rollout.branches.pt" ]; then
    (cd "$CODE" && "$PY" -m anthropocene_rl.r6.r6_branches verify-report \
      --branches "$OUT/$run/rollout.branches.pt" \
      --rollout "$OUT/$run/rollout.pt" \
      --assert-h-parity \
      --out "$OUT/$run/branch-report.json") || failed=1
  else
    failed=1
  fi
done

# Part 2: binary-v1 (0x414E5436) vs json transport throughput & float32 parity probe ------
mkdir -p "$OUT/transport"
(
  cd "$CODE" && "$PY" -m anthropocene_rl.r6.r6_binary_wire parity-probe \
    --world "$WORLD" \
    --turns "$TURNS" \
    --opening-profile "$OPENING_PROFILE" \
    --out "$OUT/transport/parity.json" \
    > "$OUT/transport/parity.log" 2>&1 < /dev/null
) || failed=1

# Summarize combined WP-B + transport probe results ---------------------------------------
(cd "$CODE" && "$PY" - "$OUT" <<'PY') | tee "$OUT/summary.json"
import hashlib
import json
import os
import re
import sys

out = sys.argv[1]
summary: dict[str, object] = {"runs": {}}
runs_map: dict[str, object] = {}
shas: dict[str, str] = {}

for run in ("off", "uniform", "adaptive"):
    d = os.path.join(out, run)
    wall_path = os.path.join(d, "wall.json")
    entry = json.load(open(wall_path)) if os.path.exists(wall_path) else {}
    log_path = os.path.join(d, "collect.log")
    log_txt = open(log_path, errors="replace").read() if os.path.exists(log_path) else ""
    m = re.search(r"Maximum resident set size \(kbytes\): (\d+)", log_txt)
    entry["peakRssGb"] = round(int(m.group(1)) / 1048576, 2) if m else None
    rollout_path = os.path.join(d, "rollout.pt")
    if os.path.exists(rollout_path):
        shas[run] = hashlib.sha256(open(rollout_path, "rb").read()).hexdigest()
        entry["rolloutSha256"] = shas[run]
    rep_path = os.path.join(d, "branch-report.json")
    if os.path.exists(rep_path):
        rep = json.load(open(rep_path))
        entry["branches"] = {
            "states": rep.get("states"),
            "branchedStates": rep.get("branchedStates"),
            "selectionRate": rep.get("selectionRate"),
            "aFirstMatchesRollout": rep.get("aFirstMatchesRollout"),
            "maxAbsHiddenDiff": rep.get("maxAbsHiddenDiff"),
            "maxAbsEpisodicDiff": rep.get("maxAbsEpisodicDiff"),
            "recurrentStateBytesPerCamp": rep.get("recurrentStateBytesPerCamp"),
            "cost": rep.get("cost"),
        }
    runs_map[run] = entry

summary["runs"] = runs_map
summary["rolloutsIdentical"] = len(shas) == 3 and len(set(shas.values())) == 1
parity_path = os.path.join(out, "transport", "parity.json")
if os.path.exists(parity_path):
    summary["transportParity"] = json.load(open(parity_path))
print(json.dumps(summary, indent=2, sort_keys=True))
PY

log "probe done failed=$failed identical=$(grep -o '"rolloutsIdentical": [a-z]*' "$OUT/summary.json" || true)"
exit "$failed"
