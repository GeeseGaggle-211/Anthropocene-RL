#!/usr/bin/env bash
# Round-6 (r6) scale-out, CPU Spot VM (anthropocene-trainer-60: 60 vCPU, 118 GB RAM).
#
# Resumable CPU tasks under one slot & memory budget with Spot preemption safety
# (resumeContinuation=4 persisting Option C1 RecurrentStateTable [36,257 B/camp for W=16;
# 3,457 B/camp for W=0 A1 ablation] + SaveCodec ANTHROPOCENE-16):
#   1. Contract-14 / Schema-33 (b39ce24 + PR #59, SmoothCalendar AnnualLandFoodOpeningConfig)
#      trajectory shard collection using transport="binary-v1" (0x414E5436 slab, verified
#      Gate 1 0.0 float32 diff, 11.92x smaller headers, 5.12x faster decode; JSON fallback),
#      writing CSR-packed model9-r6-trajectory-shard-v1 shards + Privileged v2 (9 fam / 71 rows);
#   2. Multi-stream native search payload collection (--successor-rows, RecurrentStateTable
#      fork/restore parity incl. causal W=16 episodic buffers, resumeContinuation=4 checkpoints);
#   3. 24-world DEV stateful evaluation panel (2000-2023; NEVER sealed 3000-3059) defaulting to
#      primary Option C1 (option_c1_gru_gtrxl_w16, --episodic-window 16) with RecurrentStateTable
#      observer stepping across h12, deterministic, stochastic, takeover, swap.
#
# Installs a duplicate-safe @reboot relaunch line (# r6-scaleout-cpu-queue) on Spot VMs and
# removes it automatically once DONE is written. EXIT trap uploads logs and calls shutdown_vm
# (`sudo -n shutdown -h now` unless NO_SHUTDOWN=1).
#
# Usage on the VM (detached):
#   CODE=$HOME/code/r6s/rl ATTEMPT_ID=r6-scaleout-c1 R6_TRANSPORT=binary-v1 \
#     setsid nohup bash $CODE/ops/r6/scaleout/cpu_queue.sh \
#     > $HOME/r6/scaleout/queue.out 2>&1 < /dev/null &
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib.sh
. "$here/lib.sh"
STAGE_NAME=r6-cpu-queue

CODE="${CODE:-$(cd "$here/../../.." && pwd)}"
PY="${PY:-$HOME/m9-bench/venv/bin/python}"
WORK="${WORK:-$HOME/r6/scaleout}"
ATTEMPT_ID="${ATTEMPT_ID:-r6-scaleout-c1}"
DRY_RUN="${DRY_RUN:-0}"

# World partitions (sealed confirmation 3000-3059 strictly refused).
FIT_WORLDS="${FIT_WORLDS:-$R6_FIT_WORLDS}"
CAL_WORLDS="${CAL_WORLDS:-$R6_CAL_WORLDS}"
RESERVED_WORLDS="${RESERVED_WORLDS:-$R6_RESERVED_WORLDS}"
PANEL_WORLDS="${PANEL_WORLDS:-$R6_DEV_PANEL_WORLDS}"

# Contract 14 / SmoothCalendar / Option C1 / Spot settings.
HORIZON_YEARS="${HORIZON_YEARS:-1000.0}"
DECISION_LIMIT="${DECISION_LIMIT:-256}"
MAX_SLOTS="${MAX_SLOTS:-16}"
MIN_FREE_GB="${MIN_FREE_GB:-20}"
CHECKPOINT_KEEP="${CHECKPOINT_KEEP:-2}"
RUN_SHARDS="${RUN_SHARDS:-1}"
RUN_SEARCH="${RUN_SEARCH:-1}"
RUN_PANEL="${RUN_PANEL:-1}"
PANEL_ARM="${PANEL_ARM:-option_c1_gru_gtrxl_w16}"
EPISODIC_WINDOW="${EPISODIC_WINDOW:-16}"
PANEL_MODES="${PANEL_MODES:-h12,deterministic,stochastic}"
ACTOR_CKPT="${ACTOR_CKPT:-$WORK/actor/r6-actor.pt}"

export ANTHROPOCENE_DOTNET="${ANTHROPOCENE_DOTNET:-/usr/bin/dotnet}"
export ANTHROPOCENE_MODEL9_BRIDGE="${ANTHROPOCENE_MODEL9_BRIDGE:-$CODE/integration/bin/model9/Anthropocene.Model9Bridge.dll}"
export PYTHONPATH="$CODE/src" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export R6_CONTRACT_VERSION R6_ACTION_SCHEMA R6_AGENT_OBS_SCHEMA R6_PRIVILEGED_SCHEMA
export R6_RESUME_CONTINUATION R6_TRANSPORT R6_BINARY_SLAB_MAGIC R6_OPENING_PROFILE

mkdir -p "$WORK" "$WORK/logs"
LOG_FILE="$WORK/queue.log"
memwatch_pid=""

exec 8> "$WORK/cpu_queue.lock"
flock -n 8 || { echo "another r6 cpu_queue.sh holds $WORK/cpu_queue.lock" >&2; exit 3; }

REBOOT_TAG="# r6-scaleout-cpu-queue"
REBOOT_LINE="@reboot sleep 120; CODE=$CODE WORK=$WORK ATTEMPT_ID=$ATTEMPT_ID bash $here/cpu_queue.sh >> $WORK/queue.out 2>&1 < /dev/null $REBOOT_TAG"
reboot_installed() { crontab -l 2> /dev/null | grep -qF -- "$REBOOT_TAG"; }
install_reboot() {
  reboot_installed && return 0
  { crontab -l 2> /dev/null || true; echo "$REBOOT_LINE"; } | crontab - \
    && log "installed @reboot relaunch: $REBOOT_LINE"
}
remove_reboot() {
  reboot_installed || return 0
  { crontab -l 2> /dev/null | grep -vF -- "$REBOOT_TAG" || true; } | crontab - \
    && log "removed @reboot relaunch"
}

if [ -f "$WORK/DONE" ] && [ "$DRY_RUN" != "1" ]; then
  remove_reboot
  log "already done ($WORK/DONE); nothing to run"
  exit 0
fi

finish() {
  local status=$?
  trap - EXIT
  [ -n "$memwatch_pid" ] && kill "$memwatch_pid" 2> /dev/null || true
  if [ "$status" -eq 0 ]; then
    log "cpu queue finished"
  else
    log "cpu queue ended status=$status"
  fi
  [ -f "$WORK/memwatch.csv" ] && log "memory: $(memwatch_peak "$WORK/memwatch.csv")"
  echo "$status $(ts)" > "$WORK/EXIT_STATUS"
  if [ "$DRY_RUN" != "1" ]; then
    for f in queue.log queue.out memwatch.csv EXIT_STATUS DONE; do
      [ -f "$WORK/$f" ] && gcs_put "$WORK/$f" "$SCALEOUT_GCS/$ATTEMPT_ID/cpu-logs/$f"
    done
    [ -d "$WORK/logs" ] && gcs_sync "$WORK/logs" "$SCALEOUT_GCS/$ATTEMPT_ID/cpu-logs/tasks"
  fi
  shutdown_vm
  exit "$status"
}
trap finish EXIT
trap 'log "signal received"; exit 143' TERM INT HUP

run_cmd() {
  if [ "$DRY_RUN" = "1" ]; then
    log "[DRY_RUN] $*"
    return 0
  fi
  "$@"
}

# 1. Preflight & Normative Guards ---------------------------------------------------------
log "start attempt=$ATTEMPT_ID panel_arm=$PANEL_ARM episodic_window=$EPISODIC_WINDOW code=$CODE work=$WORK transport=$R6_TRANSPORT magic=$R6_BINARY_SLAB_MAGIC resumeContinuation=$R6_RESUME_CONTINUATION dry_run=$DRY_RUN"

case "$EPISODIC_WINDOW" in
  ''|*[!0-9]*) die "EPISODIC_WINDOW must be a non-negative integer, got '$EPISODIC_WINDOW'" ;;
esac
# Sealed confirmation seeds 3000-3059 are strictly refused across all CPU tasks.
guard_sealed_seeds "$FIT_WORLDS" "$CAL_WORLDS" "$RESERVED_WORLDS" "$PANEL_WORLDS"
guard_reserved_seeds "$FIT_WORLDS" "$PANEL_WORLDS"
r6_validate_transport "$R6_TRANSPORT"

if [ "$DRY_RUN" != "1" ]; then
  require_file "$PY" "venv python"
  require_file "$ANTHROPOCENE_DOTNET" "dotnet runtime"
  require_file "$ANTHROPOCENE_MODEL9_BRIDGE" "Model9Bridge v14 assembly"
  [ -z "$(git -C "$CODE" status --porcelain 2> /dev/null)" ] \
    || die "learner checkout is dirty: production collection/search requires a clean commit"
  free_gb=$(disk_free_gb "$WORK")
  [ "$free_gb" -ge "${MIN_DISK_GB:-40}" ] \
    || die "only ${free_gb} GB free under $WORK (need ${MIN_DISK_GB:-40})"

  md() {
    curl -s -m 5 -H "Metadata-Flavor: Google" \
      "http://metadata.google.internal/computeMetadata/v1/instance/scheduling/$1" 2> /dev/null \
      || true
  }
  provisioning="$(md provisioning-model)"
  preemptible="$(md preemptible)"
  log "scheduling: provisioning-model=${provisioning:-?} preemptible=${preemptible:-?}"
  if [ "${REQUIRE_SPOT:-1}" = "1" ] && [ "$provisioning" != "SPOT" ] && [ "$preemptible" != "TRUE" ]; then
    die "CPU queue requires a Spot VM (resumeContinuation=$R6_RESUME_CONTINUATION enabled), or set REQUIRE_SPOT=0"
  fi

  if [ "${INSTALL_REBOOT:-1}" = "1" ]; then
    install_reboot
  fi
  log "$(raise_nofile)"
  memwatch_pid=$(memwatch_start "$WORK/memwatch.csv" 120)
fi

# 2. Task 1: Contract-14 / SmoothCalendar CSR Trajectory Shard Collection -----------------
SHARDS_OUT="$WORK/shards"
mkdir -p "$SHARDS_OUT"
if [ "$RUN_SHARDS" = "1" ] && [ ! -f "$WORK/SHARDS_DONE" ]; then
  log "collecting Contract-14 CSR shards (profile=$R6_OPENING_PROFILE, horizon=${HORIZON_YEARS}y, transport=$R6_TRANSPORT)"
  for split in "fit:$FIT_WORLDS" "cal:$CAL_WORLDS"; do
    split_name="${split%%:*}"
    split_worlds="${split#*:}"
    if [ -f "$SHARDS_OUT/$split_name/DONE" ]; then
      log "shards/$split_name already done; skipping"
      continue
    fi
    run_cmd "$PY" -m anthropocene_rl.r6.r6_bridge collect-shards \
      --worlds "$split_worlds" \
      --opening-profile "$R6_OPENING_PROFILE" \
      --episode-horizon-years "$HORIZON_YEARS" \
      --decision-limit "$DECISION_LIMIT" \
      --transport "$R6_TRANSPORT" \
      --contract-version "$R6_CONTRACT_VERSION" \
      --resume-continuation "$R6_RESUME_CONTINUATION" \
      --checkpoint-keep "$CHECKPOINT_KEEP" \
      --persist-recurrent-state-table \
      --slots "$MAX_SLOTS" --min-free-gb "$MIN_FREE_GB" \
      --resume \
      --out-dir "$SHARDS_OUT/$split_name"
    if [ "$DRY_RUN" != "1" ]; then
      touch "$SHARDS_OUT/$split_name/DONE"
      gcs_sync "$SHARDS_OUT/$split_name" "$SHARDS_GCS/$ATTEMPT_ID/$split_name" '.*\.resume\.pt$'
    fi
  done
  [ "$DRY_RUN" = "1" ] || touch "$WORK/SHARDS_DONE"
fi

# 3. Task 2: Native Multi-Stream Search Payloads (Fit + Reserved) -------------------------
SEARCH_OUT="$WORK/search"
mkdir -p "$SEARCH_OUT"
if [ "$RUN_SEARCH" = "1" ] && [ ! -f "$WORK/SEARCH_DONE" ]; then
  log "collecting native r6 search payloads (--successor-rows, resumeContinuation=$R6_RESUME_CONTINUATION)"
  for bucket in "reserved:$RESERVED_WORLDS" "fit:$FIT_WORLDS"; do
    bucket_name="${bucket%%:*}"
    bucket_worlds="${bucket#*:}"
    if [ -f "$SEARCH_OUT/$bucket_name/DONE" ]; then
      log "search/$bucket_name already done; skipping"
      continue
    fi
    run_cmd "$PY" -m anthropocene_rl.r6.r6_search collect \
      --worlds "$bucket_worlds" \
      --opening-profile "$R6_OPENING_PROFILE" \
      --episode-horizon-years "$HORIZON_YEARS" \
      --transport "$R6_TRANSPORT" \
      --resume-continuation "$R6_RESUME_CONTINUATION" \
      --checkpoint-keep "$CHECKPOINT_KEEP" \
      --persist-recurrent-state-table \
      --successor-rows \
      --slots "$MAX_SLOTS" --min-free-gb "$MIN_FREE_GB" \
      --resume \
      --out-dir "$SEARCH_OUT/$bucket_name"
    if [ "$DRY_RUN" != "1" ]; then
      touch "$SEARCH_OUT/$bucket_name/DONE"
      gcs_sync "$SEARCH_OUT/$bucket_name" "$SCALEOUT_GCS/$ATTEMPT_ID/search/$bucket_name" '.*\.resume\.pt$'
    fi
  done
  [ "$DRY_RUN" = "1" ] || touch "$WORK/SEARCH_DONE"
fi

# 4. Task 3: 24-World DEV Stateful Evaluation Panel (2000-2023; NEVER 3000-3059) ----------
PANEL_OUT="$WORK/panel"
mkdir -p "$PANEL_OUT"
if [ "$RUN_PANEL" = "1" ] && [ ! -f "$WORK/PANEL_DONE" ]; then
  log "running 24-world DEV stateful evaluation panel arm=$PANEL_ARM episodic_window=$EPISODIC_WINDOW worlds=$PANEL_WORLDS modes=$PANEL_MODES"
  run_cmd "$PY" -m anthropocene_rl.r6.r6_eval panel \
    --arm "$PANEL_ARM" \
    --episodic-window "$EPISODIC_WINDOW" \
    --worlds "$PANEL_WORLDS" \
    --modes "$PANEL_MODES" \
    --checkpoint "$ACTOR_CKPT" \
    --opening-profile "$R6_OPENING_PROFILE" \
    --episode-horizon-years "$HORIZON_YEARS" \
    --transport "$R6_TRANSPORT" \
    --slots "$MAX_SLOTS" \
    --out-dir "$PANEL_OUT"
  if [ "$DRY_RUN" != "1" ]; then
    touch "$WORK/PANEL_DONE"
    gcs_sync "$PANEL_OUT" "$SCALEOUT_GCS/$ATTEMPT_ID/panel"
  fi
fi

if [ "$DRY_RUN" != "1" ]; then
  remove_reboot
  touch "$WORK/DONE"
  gcs_put "$WORK/DONE" "$SCALEOUT_GCS/$ATTEMPT_ID/cpu-logs/DONE"
fi
log "all requested r6 CPU tasks complete (attempt=$ATTEMPT_ID, dry_run=$DRY_RUN)"
