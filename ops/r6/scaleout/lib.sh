# Shared helpers for the r6 scale-out and pilot scripts (sourced, not executed).
# Every function is safe under `set -u`; sourcing this file starts no work on its own.

# Canonical GCS bucket layout for Round 6.
GCS_ROOT="${GCS_ROOT:-gs://anthropocene-rl-datasets-508912/model9/r6}"
SCALEOUT_GCS="${SCALEOUT_GCS:-$GCS_ROOT/scaleout}"
SHARDS_GCS="${SHARDS_GCS:-$GCS_ROOT/shards}"
PILOT_GCS="${PILOT_GCS:-$GCS_ROOT/pilot}"

# Locked Contract 14 / Schema 33 / Transport / Resume constants (IF-1, IF-7).
R6_CONTRACT_VERSION="${R6_CONTRACT_VERSION:-14}"
R6_ACTION_SCHEMA="${R6_ACTION_SCHEMA:-13}"
R6_AGENT_OBS_SCHEMA="${R6_AGENT_OBS_SCHEMA:-33}"
R6_PRIVILEGED_SCHEMA="${R6_PRIVILEGED_SCHEMA:-2}"
R6_SAVE_CODEC_MAGIC="${R6_SAVE_CODEC_MAGIC:-ANTHROPOCENE-16}"
R6_RESUME_CONTINUATION="${R6_RESUME_CONTINUATION:-4}"
R6_TRANSPORT="${R6_TRANSPORT:-binary-v1}"
R6_BINARY_SLAB_MAGIC="${R6_BINARY_SLAB_MAGIC:-0x414E5436}"
R6_OPENING_PROFILE="${R6_OPENING_PROFILE:-AnnualLandFoodOpeningConfig}"

# Sealed confirmation seeds (AGENTS.md): NEVER used before an explicitly authorized milestone.
R6_SEALED_SEED_MIN=3000
R6_SEALED_SEED_MAX=3059
R6_SEALED_SEEDS="3000-3059"

# Reserved held-out worlds (Gate (d) A-ranking only; never train or fit normalizers on these).
R6_RESERVED_SEED_MIN=90154
R6_RESERVED_SEED_MAX=90159

# Canonical Round-6 world partitions.
R6_FIT_WORLDS="${R6_FIT_WORLDS:-90100-90153,90160-90165}"
R6_CAL_WORLDS="${R6_CAL_WORLDS:-90180-90199}"
R6_RESERVED_WORLDS="${R6_RESERVED_WORLDS:-90154-90159}"
R6_DEV_PANEL_WORLDS="${R6_DEV_PANEL_WORLDS:-2000-2023}"

# Normative AGENTS.md VM scale-out design: >= 3 matched arms x >= 5 paired optimizer seeds (15 runs).
R6_MIN_VM_ARMS=3
R6_MIN_VM_SEEDS=5
R6_DEFAULT_ARMS="option_c1_gru_gtrxl_w16,option_a1_gru_dt,stateless_v2"
R6_DEFAULT_SEEDS="0,1,2,3,4"

# Locked 3-group actor AdamW learning rates (IF-8).
R6_ACTOR_PARAM_GROUPS="${R6_ACTOR_PARAM_GROUPS:-encoder:1e-6,gru:1e-5,heads:3e-5}"
R6_ACTOR_WEIGHT_DECAY="${R6_ACTOR_WEIGHT_DECAY:-1e-4}"
R6_ACTOR_WARMUP_STEPS="${R6_ACTOR_WARMUP_STEPS:-12}"

ts() { date -u +%FT%TZ; }
log() { echo "$(ts) [${STAGE_NAME:-r6-scaleout}] $*" | tee -a "${LOG_FILE:-/dev/null}" >&2; }
die() { log "FAIL $*"; exit 1; }

# join_paths DIR NAME... -> "DIR/NAME1 DIR/NAME2 ..."
join_paths() {
  local d=$1
  shift
  local out=() n
  for n in "$@"; do
    out+=("$d/$n")
  done
  echo "${out[*]}"
}

# raise_nofile: raise soft open-file limit to hard limit for mmap trajectory shards.
raise_nofile() {
  local hard
  hard=$(ulimit -Hn)
  ulimit -Sn "$hard" 2> /dev/null || ulimit -Sn 65536 2> /dev/null || true
  echo "open-file limit soft=$(ulimit -Sn) hard=$(ulimit -Hn)"
}

mem_available_gb() { awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo; }
disk_free_gb() { df -Pk "$1" | awk 'NR==2{print int($4/1048576)}'; }

require_file() { [ -e "$1" ] || die "missing $1${2:+ ($2)}"; }
sha256_of() { sha256sum "$1" | cut -d' ' -f1; }

# r6_validate_transport: enforce locked IPC transport options ("binary-v1" or "json").
r6_validate_transport() {
  local transport="${1:-$R6_TRANSPORT}"
  case "$transport" in
    binary-v1|json) return 0 ;;
    *) die "unsupported R6_TRANSPORT='$transport' (expected 'binary-v1' or 'json')" ;;
  esac
}

# _check_seed_range_overlap SPEC LABEL MIN_FORBIDDEN MAX_FORBIDDEN
# Parses comma/space-separated integers and A-B / A..B ranges, refusing any overlap.
_check_seed_range_overlap() {
  local spec=$1 label=$2 min_b=$3 max_b=$4
  local normalized tok lo hi
  normalized="${spec//,/ }"
  for tok in $normalized; do
    if [[ "$tok" =~ ^([0-9]+)(-|\.\.)([0-9]+)$ ]]; then
      lo=$((10#${BASH_REMATCH[1]}))
      hi=$((10#${BASH_REMATCH[3]}))
      if [ "$lo" -gt "$hi" ]; then
        die "invalid seed range '$tok' (start > end)"
      fi
    elif [[ "$tok" =~ ^[0-9]+$ ]]; then
      lo=$((10#$tok))
      hi=$lo
    else
      die "malformed seed token '$tok' in spec '$spec'"
    fi
    if [ "$lo" -le "$max_b" ] && [ "$hi" -ge "$min_b" ]; then
      die "refused ${label} seed overlap: token '$tok' intersects forbidden range ${min_b}-${max_b}"
    fi
  done
}

# guard_sealed_seeds SPEC...: fail closed if any world seed/range intersects 3000-3059.
guard_sealed_seeds() {
  local spec
  for spec in "$@"; do
    [ -z "$spec" ] && continue
    _check_seed_range_overlap "$spec" "sealed confirmation ($R6_SEALED_SEEDS)" \
      "$R6_SEALED_SEED_MIN" "$R6_SEALED_SEED_MAX"
  done
}

# guard_reserved_seeds SPEC...: fail closed if any training/pilot seed intersects 90154-90159.
guard_reserved_seeds() {
  local spec
  for spec in "$@"; do
    [ -z "$spec" ] && continue
    _check_seed_range_overlap "$spec" "reserved held-out (90154-90159)" \
      "$R6_RESERVED_SEED_MIN" "$R6_RESERVED_SEED_MAX"
  done
}

# validate_vm_scale_design ARMS_CSV SEEDS_CSV
# Enforces AGENTS.md VM sampling floor: >= 3 matched arms and >= 5 paired optimizer seeds (15 runs),
# with unique seed identities paired across all arms.
validate_vm_scale_design() {
  local arms_csv=$1 seeds_csv=$2
  local -a arms=() seeds=()
  local IFS=,
  read -r -a arms <<< "$arms_csv"
  read -r -a seeds <<< "$seeds_csv"

  local n_arms=0 n_seeds=0 a s
  declare -A seen_arms=() seen_seeds=()
  for a in "${arms[@]}"; do
    [ -z "$a" ] && continue
    if [ -n "${seen_arms[$a]:-}" ]; then
      die "duplicate arm '$a' in ARMS='$arms_csv'"
    fi
    seen_arms[$a]=1
    n_arms=$((n_arms + 1))
  done
  for s in "${seeds[@]}"; do
    [ -z "$s" ] && continue
    if [[ ! "$s" =~ ^[0-9]+$ ]]; then
      die "optimizer seed '$s' must be a non-negative integer"
    fi
    if [ -n "${seen_seeds[$s]:-}" ]; then
      die "duplicate optimizer seed '$s' in SEEDS='$seeds_csv'"
    fi
    seen_seeds[$s]=1
    n_seeds=$((n_seeds + 1))
  done

  if [ "${ALLOW_DIAGNOSTIC_SUBSCALE:-0}" = "1" ]; then
    [ "$n_arms" -ge 1 ] && [ "$n_seeds" -ge 1 ] || die "empty ARMS/SEEDS even under ALLOW_DIAGNOSTIC_SUBSCALE=1"
    log "ALLOW_DIAGNOSTIC_SUBSCALE=1: running non-readiness diagnostic scale (${n_arms} arms x ${n_seeds} seeds)"
    return 0
  fi

  if [ "$n_arms" -lt "$R6_MIN_VM_ARMS" ] || [ "$n_seeds" -lt "$R6_MIN_VM_SEEDS" ]; then
    die "AGENTS.md VM scale floor violated: got ${n_arms} arms x ${n_seeds} seeds (need >= ${R6_MIN_VM_ARMS} matched arms x >= ${R6_MIN_VM_SEEDS} paired seeds = 15 runs)"
  fi
  log "VM scale-out design verified: ${n_arms} matched arms x ${n_seeds} paired seeds ($((n_arms * n_seeds)) runs)"
}

# gcs_put SRC DEST: copy one file (never fails the stage; logged).
gcs_put() {
  timeout 600 gcloud storage cp --no-user-output-enabled "$1" "$2" < /dev/null \
    || log "upload failed: $1 -> $2"
}

# gcs_sync SRC_DIR DEST_DIR [EXCLUDE_REGEX]: incremental upload (never fails the stage).
gcs_sync() {
  local args=(-r)
  [ -n "${3:-}" ] && args+=(-x "$3")
  timeout 3600 gcloud storage rsync --no-user-output-enabled "${args[@]}" "$1" "$2" < /dev/null \
    || log "sync failed: $1 -> $2"
}

# gcs_fetch_dir SRC DEST: incremental download of one dataset directory.
gcs_fetch_dir() {
  local src=$1 dest=$2
  if [ -f "$dest/meta.json" ] && [ -f "$dest/.fetched" ]; then
    return 0
  fi
  if [ -f "$dest/dataset.json" ] && [ -f "$dest/.fetched" ]; then
    return 0
  fi
  mkdir -p "$dest"
  timeout 7200 gcloud storage rsync -r --no-user-output-enabled "$src" "$dest" < /dev/null \
    || die "download failed: $src"
  if [ ! -f "$dest/meta.json" ] && [ ! -f "$dest/dataset.json" ]; then
    die "no meta.json or dataset.json in $src"
  fi
  touch "$dest/.fetched"
}

# memwatch_start OUT_CSV [INTERVAL_S]: background sampler of host RAM, python RSS,
# dotnet bridge RSS, and GPU memory when present. Prints the sampler PID.
memwatch_start() {
  local out=$1 every=${2:-60}
  (
    [ -s "$out" ] || echo "utc,mem_available_gb,mem_total_gb,python_rss_sum_gb,python_rss_max_gb,dotnet_rss_sum_gb,gpu_mem_used_mib" > "$out"
    while true; do
      mem=$(awk '/MemAvailable/{a=$2} /MemTotal/{t=$2} END{printf "%.1f,%.1f", a/1048576, t/1048576}' /proc/meminfo)
      py=$(ps -C python,python3,python3.12 -o rss= 2>/dev/null | awk '{s+=$1; if($1>m)m=$1} END{printf "%.2f,%.2f", s/1048576, m/1048576}')
      dn=$(ps -C dotnet -o rss= 2>/dev/null | awk '{s+=$1} END{printf "%.2f", s/1048576}')
      gpu=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)
      echo "$(ts),$mem,$py,$dn,${gpu:-}" >> "$out"
      sleep "$every"
    done
  ) > /dev/null 2>&1 < /dev/null &
  echo $!
}

# memwatch_peak CSV -> "peak_python_rss_gb=... min_mem_available_gb=..."
memwatch_peak() {
  awk -F, 'NR>1{if($5>m)m=$5; if(a==""||$2<a)a=$2} END{printf "peak_python_rss_gb=%s min_mem_available_gb=%s\n", m, a}' "$1" 2>/dev/null
}

# shutdown_vm: stage scripts stop the VM on EXIT unless NO_SHUTDOWN=1 (interactive debugging).
shutdown_vm() {
  if [ "${NO_SHUTDOWN:-0}" = "1" ]; then
    log "NO_SHUTDOWN=1: leaving the VM running"
    return 0
  fi
  log "shutting the VM down"
  sync
  sudo -n shutdown -h now "r6 scale-out stage finished" || log "shutdown failed (sudo)"
}
