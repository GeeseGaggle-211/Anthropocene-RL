#!/usr/bin/env bash
# Round-6 (r6) scale-out, GPU VM (g2-standard-16: 1x L4 24 GB, 16 vCPU, 62 GB host RAM).
#
# Resumable P0 -> P1 -> P2 -> P3 -> P4 pipeline across 3 matched arms x 5 paired optimizer seeds
# (15 runs, AGENTS.md minimum VM scaleout design):
#   - option_c1_gru_gtrxl_w16 (PRIMARY DEFAULT): Entity Transformer v2 -> Semigroup GRU-dt ->
#     1-Layer GTrXL Episodic Cross-Attention W=16 (D=256, H=4, gate_bias=2.0) -> Post-GRU M2E
#     FiLM on Actor & TaskCritic (cost_episodic_window=0 on lean CostCritics; 36,257 B/camp);
#   - option_a1_gru_dt (ablation): Semigroup GRU-dt without episodic attention (3,457 B/camp);
#   - stateless_v2 (ablation): Entity Transformer v2 without GRU or episodic attention.
#
# Stages:
#   - P0: Normalizer (monotonic symlog +/-32 + dead-column guard), continuous-time scales, and
#         dynamic Symlog HL-Gauss (K=101) support freeze on the 60 fitting worlds (CSR shards);
#   - P1: Recurrent Actor BC + actor-from-reset DAgger (R2D2 T_burn=8..16, T_train=16..32,
#         action-history-dropout=0.25, log_std >= -2.0, GRU-dt sees executedAction NEVER teacher);
#   - P2: Recurrent Privileged v2 V-fit (9 families / 71 rows, unlocks[54], unified Symlog
#         HL-Gauss K=101 with <0.1% boundary-bin gate, aux_dynamics=0.25, GradNorm alpha=1.5,
#         --grad-clip per-encoder) + Stage-1 entity-aligned ElderActionAdvantageV2 A-fit;
#   - P3: Critic-only on-policy actor-calibration warmup (actor frozen, 4-head gate before P4);
#   - P4: Online Recurrent PPO + incremental GAE -> WP-A1 (Causal Stage-by-Stage Q-Prop) ->
#         WP-C (online Stage-2 A refit from WP-B shared_a branches), 3-group ACTOR_PARAM_GROUPS
#         AdamW (encoder:1e-6 / gru[incl. episodic_attn]:1e-5 / heads:3e-5, warmup=12, wd=1e-4),
#         transactional k3 KL rollback (target_kl=0.02), and all 6 r6_stability tripwires.
#
# Every completed stage writes a DONE marker so rerunning after Spot preemption or the 20h max-run
# resumes cleanly from resumeContinuation=4 checkpoints (persisting RecurrentStateTable +
# SaveCodec ANTHROPOCENE-16 state).
# The EXIT trap uploads logs/outputs to $SCALEOUT_GCS and runs `sudo -n shutdown -h now` on both
# success and failure (export NO_SHUTDOWN=1 to keep the VM running for debugging).
#
# Usage on the VM (detached):
#   CODE=$HOME/r6gpu/code-<sha>/rl ATTEMPT_ID=r6-scaleout-c1 \
#     setsid nohup bash $CODE/ops/r6/scaleout/gpu_queue.sh \
#     > $HOME/r6gpu/scaleout/queue.out 2>&1 < /dev/null &
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib.sh
. "$here/lib.sh"
STAGE_NAME=r6-gpu-queue

R="${R6GPU:-$HOME/r6gpu}"
CODE="${CODE:-$(cd "$here/../../.." && pwd)}"
PY="${PY:-$R/venv/bin/python}"
DATA="${DATA:-$R/shards}"
WORK="${WORK:-$R/scaleout}"
ATTEMPT_ID="${ATTEMPT_ID:-r6-scaleout-c1}"
DRY_RUN="${DRY_RUN:-0}"

# Matched 3-arm x 5-seed paired VM scaleout design (AGENTS.md: >= 3 arms x >= 5 paired seeds).
# Default arms: option_c1_gru_gtrxl_w16,option_a1_gru_dt,stateless_v2.
ARMS="${ARMS:-$R6_DEFAULT_ARMS}"
SEEDS="${SEEDS:-$R6_DEFAULT_SEEDS}"

# World partitions (sealed confirmation 3000-3059 strictly refused).
FIT_WORLDS="${FIT_WORLDS:-$R6_FIT_WORLDS}"
CAL_WORLDS="${CAL_WORLDS:-$R6_CAL_WORLDS}"
RESERVED_WORLDS="${RESERVED_WORLDS:-$R6_RESERVED_WORLDS}"
PPO_PILOT_WORLDS="${PPO_PILOT_WORLDS:-91100-91159}"
ACTOR_GATE_WORLDS="${ACTOR_GATE_WORLDS:-91200-91219}"

# Stage toggles & R2D2 / PPO hyperparameters.
RUN_P0="${RUN_P0:-1}"
RUN_P1="${RUN_P1:-1}"
RUN_P2="${RUN_P2:-1}"
RUN_P3="${RUN_P3:-1}"
RUN_P4="${RUN_P4:-1}"
P4_MODE="${P4_MODE:-wp_c}" # incremental Q9 flag: gae | wp_a1 | wp_c
T_BURN="${T_BURN:-8}"
T_TRAIN="${T_TRAIN:-32}"
ACTION_HISTORY_DROPOUT="${ACTION_HISTORY_DROPOUT:-0.25}"
AUX_DYNAMICS_WEIGHT="${AUX_DYNAMICS_WEIGHT:-0.25}"
HL_GAUSS_BINS="${HL_GAUSS_BINS:-101}"
TARGET_KL="${TARGET_KL:-0.02}"
THREADS="${THREADS:-12}"
JOBS="${JOBS:-1}"
UPLOAD_EVERY="${UPLOAD_EVERY:-1800}"
RESUME_EVERY="${RESUME_EVERY:-100}"

export ANTHROPOCENE_DOTNET="${ANTHROPOCENE_DOTNET:-$R/bridge/dotnet/dotnet}"
export ANTHROPOCENE_MODEL9_BRIDGE="${ANTHROPOCENE_MODEL9_BRIDGE:-$R/bridge/bridge/Anthropocene.Model9Bridge.dll}"
export TORCH_DISABLE_NATIVE_JIT=1 PYTHONUNBUFFERED=1 PYTHONPATH="$CODE/src"
export R6_CONTRACT_VERSION R6_ACTION_SCHEMA R6_AGENT_OBS_SCHEMA R6_PRIVILEGED_SCHEMA
export R6_RESUME_CONTINUATION R6_TRANSPORT R6_BINARY_SLAB_MAGIC R6_OPENING_PROFILE

mkdir -p "$WORK" "$DATA"
LOG_FILE="$WORK/queue.log"
memwatch_pid=""
uploader_pid=""

exec 8> "$WORK/gpu_queue.lock"
flock -n 8 || { echo "another r6 gpu_queue.sh holds $WORK/gpu_queue.lock" >&2; exit 3; }

finish() {
  local status=$?
  trap - EXIT
  [ -n "$uploader_pid" ] && kill "$uploader_pid" 2> /dev/null || true
  [ -n "$memwatch_pid" ] && kill "$memwatch_pid" 2> /dev/null || true
  if [ "$status" -eq 0 ]; then
    log "gpu queue finished"
  else
    log "gpu queue FAILED status=$status"
  fi
  [ -f "$WORK/memwatch.csv" ] && log "memory: $(memwatch_peak "$WORK/memwatch.csv")"
  echo "$status $(ts)" > "$WORK/EXIT_STATUS"
  if [ "$DRY_RUN" != "1" ]; then
    for stage_dir in p0 p1 p2 p3 p4; do
      [ -d "$WORK/$stage_dir" ] \
        && gcs_sync "$WORK/$stage_dir" "$SCALEOUT_GCS/$ATTEMPT_ID/$stage_dir" '.*\.tmp\.pt$'
    done
    for f in queue.log queue.out memwatch.csv EXIT_STATUS DONE; do
      [ -f "$WORK/$f" ] && gcs_put "$WORK/$f" "$SCALEOUT_GCS/$ATTEMPT_ID/gpu-logs/$f"
    done
  fi
  shutdown_vm
  exit "$status"
}
trap finish EXIT
trap 'log "signal received"; exit 143' TERM INT HUP

arm_flags_for() {
  local arm=$1
  case "$arm" in
    option_c1_gru_gtrxl_w16)
      echo "--episodic-window 16 --cost-episodic-window 0"
      ;;
    option_a1_gru_dt)
      echo "--episodic-window 0 --cost-episodic-window 0"
      ;;
    stateless_v2)
      echo "--no-gru --episodic-window 0 --cost-episodic-window 0"
      ;;
    option_c1_split_gru)
      echo "--split-task-gru --episodic-window 16 --cost-episodic-window 0"
      ;;
    *)
      die "unknown arm '$arm' (expected option_c1_gru_gtrxl_w16, option_a1_gru_dt, stateless_v2, or option_c1_split_gru)"
      ;;
  esac
}

run_cmd() {
  if [ "$DRY_RUN" = "1" ]; then
    log "[DRY_RUN] $*"
    return 0
  fi
  "$@"
}

# 1. Preflight & Normative Guards ---------------------------------------------------------
log "start attempt=$ATTEMPT_ID arms=$ARMS code=$CODE transport=$R6_TRANSPORT resumeContinuation=$R6_RESUME_CONTINUATION p4_mode=$P4_MODE dry_run=$DRY_RUN"

# Sealed confirmation seeds 3000-3059 are strictly refused in every world spec.
guard_sealed_seeds "$FIT_WORLDS" "$CAL_WORLDS" "$RESERVED_WORLDS" "$PPO_PILOT_WORLDS" "$ACTOR_GATE_WORLDS"
# Training/fitting worlds may never include reserved Gate (d) worlds 90154-90159.
guard_reserved_seeds "$FIT_WORLDS" "$PPO_PILOT_WORLDS"
# Enforce AGENTS.md >= 3 matched arms x >= 5 paired seeds (15 runs).
validate_vm_scale_design "$ARMS" "$SEEDS"
r6_validate_transport "$R6_TRANSPORT"

case "$P4_MODE" in
  gae|wp_a1|wp_c) ;;
  *) die "unsupported P4_MODE='$P4_MODE' (expected gae, wp_a1, or wp_c)" ;;
esac

if [ "$DRY_RUN" != "1" ]; then
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader >> "$LOG_FILE" 2>&1 \
    || die "nvidia-smi failed"
  require_file "$PY" "venv python"
  require_file "$ANTHROPOCENE_DOTNET" "dotnet runtime"
  require_file "$ANTHROPOCENE_MODEL9_BRIDGE" "Model9Bridge v14 assembly"
  "$PY" - <<'PY' >> "$LOG_FILE" 2>&1 || die "torch CUDA / float32 precision check failed"
import torch
assert torch.cuda.is_available(), "CUDA unavailable"
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
print("torch", torch.__version__, "cuda", torch.version.cuda, torch.cuda.get_device_name(0))
PY
  free_gb=$(disk_free_gb "$WORK")
  [ "$free_gb" -ge "${MIN_DISK_GB:-40}" ] \
    || die "only ${free_gb} GB free under $WORK (need ${MIN_DISK_GB:-40})"
  log "disk free ${free_gb} GB, MemAvailable $(mem_available_gb) GB, $(raise_nofile)"

  # Fast r6 unit self-check before starting expensive GPU fits.
  (cd "$CODE" && timeout 600 "$PY" -m pytest -q -p no:cacheprovider \
    tests/test_r6_contracts_and_codec.py tests/test_r6_memory.py tests/test_r6_returns.py \
    > "$WORK/r6-selftest.log" 2>&1 < /dev/null) \
    || die "r6 preflight unit self-check failed (see r6-selftest.log)"

  memwatch_pid=$(memwatch_start "$WORK/memwatch.csv" 60)
  (
    while sleep "$UPLOAD_EVERY"; do
      for stage_dir in p0 p1 p2 p3 p4; do
        [ -d "$WORK/$stage_dir" ] \
          && gcs_sync "$WORK/$stage_dir" "$SCALEOUT_GCS/$ATTEMPT_ID/$stage_dir" '.*\.tmp\.pt$'
      done
      gcs_put "$WORK/queue.log" "$SCALEOUT_GCS/$ATTEMPT_ID/gpu-logs/queue.log"
      gcs_put "$WORK/memwatch.csv" "$SCALEOUT_GCS/$ATTEMPT_ID/gpu-logs/memwatch.csv"
    done
  ) > /dev/null 2>&1 < /dev/null &
  uploader_pid=$!
fi

IFS=, read -r -a ARM_LIST <<< "$ARMS"
IFS=, read -r -a SEED_LIST <<< "$SEEDS"

# 2. Stage P0: Contract, Normalizer, Scales & Dynamic HL-Gauss Support Freeze -------------
P0_DIR="$WORK/p0"
mkdir -p "$P0_DIR"
if [ "$RUN_P0" = "1" ] && [ ! -f "$P0_DIR/DONE" ]; then
  log "stage P0: freezing normalizer (symlog +/-32 + dead-column mask), scales & HL-Gauss (K=$HL_GAUSS_BINS)"
  run_cmd "$PY" -m anthropocene_rl.r6.r6_normalizer freeze \
    --shards "$DATA/fit" \
    --fit-worlds "$FIT_WORLDS" \
    --hl-gauss-bins "$HL_GAUSS_BINS" \
    --contract-version "$R6_CONTRACT_VERSION" \
    --out-dir "$P0_DIR"
  [ "$DRY_RUN" = "1" ] || touch "$P0_DIR/DONE"
fi

# 3. Stage P1: Recurrent Actor BC + DAgger (3 Arms x 5 Paired Seeds) ----------------------
P1_DIR="$WORK/p1"
mkdir -p "$P1_DIR"
if [ "$RUN_P1" = "1" ]; then
  for arm in "${ARM_LIST[@]}"; do
    arm_flags=$(arm_flags_for "$arm")
    for seed in "${SEED_LIST[@]}"; do
      out_run="$P1_DIR/$arm/seed-$seed"
      mkdir -p "$out_run"
      if [ -f "$out_run/DONE" ]; then
        log "stage P1 skip completed $arm/seed-$seed"
        continue
      fi
      log "stage P1 BC+DAgger arm=$arm seed=$seed (T_burn=$T_BURN T_train=$T_TRAIN action_hist_drop=$ACTION_HISTORY_DROPOUT)"
      # shellcheck disable=SC2086
      run_cmd "$PY" -m anthropocene_rl.r6.r6_bc \
        --arm "$arm" --seed "$seed" $arm_flags \
        --fit-shards "$DATA/fit" --cal-shards "$DATA/cal" \
        --normalizer "$P0_DIR/normalizer.pt" \
        --t-burn "$T_BURN" --t-train "$T_TRAIN" \
        --action-history-dropout "$ACTION_HISTORY_DROPOUT" \
        --resume-continuation "$R6_RESUME_CONTINUATION" \
        --resume-every "$RESUME_EVERY" \
        --threads "$THREADS" --device cuda \
        --out-dir "$out_run"
      [ "$DRY_RUN" = "1" ] || touch "$out_run/DONE"
    done
  done
fi

# 4. Stage P2: Recurrent Privileged v2 V-Fit + aux_dynamics + Stage-1 A-Fit ---------------
P2_DIR="$WORK/p2"
mkdir -p "$P2_DIR"
if [ "$RUN_P2" = "1" ]; then
  for arm in "${ARM_LIST[@]}"; do
    arm_flags=$(arm_flags_for "$arm")
    for seed in "${SEED_LIST[@]}"; do
      out_run="$P2_DIR/$arm/seed-$seed"
      mkdir -p "$out_run"
      if [ -f "$out_run/DONE" ]; then
        log "stage P2 skip completed $arm/seed-$seed"
        continue
      fi
      log "stage P2 V-fit+aux_dynamics+A-fit arm=$arm seed=$seed (HL-Gauss K=$HL_GAUSS_BINS, aux_dyn=$AUX_DYNAMICS_WEIGHT)"
      # shellcheck disable=SC2086
      run_cmd "$PY" -m anthropocene_rl.r6.r6_v_fit \
        --arm "$arm" --seed "$seed" $arm_flags \
        --fit-shards "$DATA/fit" --cal-shards "$DATA/cal" \
        --normalizer "$P0_DIR/normalizer.pt" \
        --hl-gauss-support "$P0_DIR/hl_gauss_support.json" \
        --aux-dynamics-weight "$AUX_DYNAMICS_WEIGHT" \
        --gradnorm-alpha 1.5 --grad-clip per-encoder \
        --t-burn "$T_BURN" --t-train "$T_TRAIN" \
        --resume-every "$RESUME_EVERY" \
        --threads "$THREADS" --device cuda \
        --out-dir "$out_run"
      # shellcheck disable=SC2086
      run_cmd "$PY" -m anthropocene_rl.r6.r6_a_fit \
        --stage 1 --arm "$arm" --seed "$seed" $arm_flags \
        --critic-checkpoint "$out_run/critic.pt" \
        --search-shards "$DATA/search" \
        --reserved-worlds "$RESERVED_WORLDS" \
        --device cuda --out-dir "$out_run"
      [ "$DRY_RUN" = "1" ] || touch "$out_run/DONE"
    done
  done
fi

# 5. Stage P3: Critic-Only On-Policy Actor-Calibration Warmup -----------------------------
P3_DIR="$WORK/p3"
mkdir -p "$P3_DIR"
if [ "$RUN_P3" = "1" ]; then
  for arm in "${ARM_LIST[@]}"; do
    arm_flags=$(arm_flags_for "$arm")
    for seed in "${SEED_LIST[@]}"; do
      out_run="$P3_DIR/$arm/seed-$seed"
      mkdir -p "$out_run"
      if [ -f "$out_run/DONE" ]; then
        log "stage P3 skip completed $arm/seed-$seed"
        continue
      fi
      log "stage P3 critic-only actor-calibration warmup arm=$arm seed=$seed (actor frozen)"
      # shellcheck disable=SC2086
      run_cmd "$PY" -m anthropocene_rl.r6.r6_training warmup-critics \
        --arm "$arm" --seed "$seed" $arm_flags \
        --actor-checkpoint "$P1_DIR/$arm/seed-$seed/actor.pt" \
        --critic-checkpoint "$P2_DIR/$arm/seed-$seed/critic.pt" \
        --advantage-checkpoint "$P2_DIR/$arm/seed-$seed/advantage.pt" \
        --pilot-worlds "$PPO_PILOT_WORLDS" \
        --actor-gate-worlds "$ACTOR_GATE_WORLDS" \
        --transport "$R6_TRANSPORT" \
        --opening-profile "$R6_OPENING_PROFILE" \
        --resume-continuation "$R6_RESUME_CONTINUATION" \
        --device cuda --out-dir "$out_run"
      [ "$DRY_RUN" = "1" ] || touch "$out_run/DONE"
    done
  done
fi

# 6. Stage P4: Online Recurrent PPO + Causal Q-Prop + WP-B/WP-C ---------------------------
P4_DIR="$WORK/p4"
mkdir -p "$P4_DIR"
if [ "$RUN_P4" = "1" ]; then
  for arm in "${ARM_LIST[@]}"; do
    arm_flags=$(arm_flags_for "$arm")
    for seed in "${SEED_LIST[@]}"; do
      out_run="$P4_DIR/$arm/seed-$seed"
      mkdir -p "$out_run"
      if [ -f "$out_run/DONE" ]; then
        log "stage P4 skip completed $arm/seed-$seed"
        continue
      fi
      log "stage P4 PPO arm=$arm seed=$seed mode=$P4_MODE groups=$R6_ACTOR_PARAM_GROUPS warmup=$R6_ACTOR_WARMUP_STEPS target_kl=$TARGET_KL"
      # shellcheck disable=SC2086
      run_cmd "$PY" -m anthropocene_rl.r6.r6_training ppo \
        --arm "$arm" --seed "$seed" $arm_flags \
        --checkpoint "$P3_DIR/$arm/seed-$seed/composed.pt" \
        --pilot-worlds "$PPO_PILOT_WORLDS" \
        --p4-mode "$P4_MODE" \
        --actor-param-groups "$R6_ACTOR_PARAM_GROUPS" \
        --actor-weight-decay "$R6_ACTOR_WEIGHT_DECAY" \
        --actor-warmup-steps "$R6_ACTOR_WARMUP_STEPS" \
        --target-kl "$TARGET_KL" \
        --t-burn "$T_BURN" --t-train "$T_TRAIN" \
        --transport "$R6_TRANSPORT" \
        --opening-profile "$R6_OPENING_PROFILE" \
        --resume-continuation "$R6_RESUME_CONTINUATION" \
        --persist-recurrent-state-table \
        --enable-six-tripwires \
        --device cuda --out-dir "$out_run"
      [ "$DRY_RUN" = "1" ] || touch "$out_run/DONE"
    done
  done
fi

if [ "$DRY_RUN" != "1" ]; then
  touch "$WORK/DONE"
fi
log "all requested r6 GPU stages complete (attempt=$ATTEMPT_ID, dry_run=$DRY_RUN)"
