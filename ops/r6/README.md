# Round-6 (`r6`) Scale-Out & Pilot Operations

Operator runbook for GCP VM scale-out training, CPU collection/evaluation, and pilot probes for the
Round-6 Village Elder architecture (`docs/ELDER_R6_ARCHITECTURE_AND_PLUMBING.md`).

Nothing here runs automatically on merge or locally. Operators launch the VM queues explicitly;
every scale-out queue script is resumable, persists `RecurrentStateTable` alongside `"ANTHROPOCENE-16"`
(`resumeContinuation=4`), uploads artifacts to `gs://anthropocene-rl-datasets-508912/model9/r6/`,
and terminates the VM via `sudo -n shutdown -h now` in an `EXIT` trap on both success and failure
(set `NO_SHUTDOWN=1` to keep the VM running for interactive debugging).

## 1. Normative Sampling & Sealed-Seed Rules (`AGENTS.md`)

1. **Local Machine (Validation & Diagnostic Probes Only):**
   - Maximum **3 seeds** (`<= 3`) for any local probe (`r6_long_lag_diag`, `r6_live_e2e`, unit tests, smoke checks).
   - Local results are strictly diagnostic and may **never** select an arm, tune a treatment, or establish readiness.
2. **Readiness-Bearing VM Scale-Out (Mandatory Minimum):**
   - Every readiness-bearing comparison on the VM runs at least **3 matched arms x 5 paired optimizer seeds (`15` runs)** with identical seed identities (`0,1,2,3,4`) paired across all arms:
     - `option_c1_gru_gtrxl_w16` (**Primary Default**, `--episodic-window 16 --cost-episodic-window 0`): `Entity Transformer v2 -> SemigroupLayerNormGRU D=256 -> 1-Layer GTrXL Episodic Cross-Attention W=16 (D=256, H=4, gate_bias=2.0) -> Post-GRU M2E FiLM` on `ElderActorV2` + `ElderTaskCriticV2` (`cost_episodic_window=0` on lean `ElderCostCriticsV2`), 4-stage autoregressive decoder, shared Privileged v2 critic + `aux_dynamics`; `ElderMemoryState = 36,257 B (~35.4 KiB)/camp` (`~7.75 MiB` @ `16x14` WP-B branches). Promoted to primary default after both 3-seed synthetic (`r6_long_lag_diag.py`) and real `b39ce24 + #59` live (`r6_live_e2e.py` Gate 5) diagnostics triggered `gtrxl_warranted=True` on 3/3 seeds.
     - `option_a1_gru_dt` (Paired Ablation, `--episodic-window 0 --cost-episodic-window 0`): `SemigroupLayerNormGRU D=256` without episodic cross-attention (`ElderMemoryState = 3,457 B/camp`, `756.2 KiB` @ `16x14`).
     - `stateless_v2` (Paired Ablation, `--no-gru --episodic-window 0 --cost-episodic-window 0`): Entity Transformer v2 (`use_gru=False`, `h_t = 0`), Symlog HL-Gauss `K=101`, Action Schema `13`.
   - `ops/r6/scaleout/lib.sh` enforces `validate_vm_scale_design` (`>= 3` arms and `>= 5` paired seeds) unless `ALLOW_DIAGNOSTIC_SUBSCALE=1` is explicitly exported for a non-readiness engineering probe.
3. **Sealed Confirmation Seeds (`3000-3059`):**
   - **Confirmation seeds `3000-3059` are strictly sealed** until an explicitly authorized final confirmation milestone.
   - `guard_sealed_seeds` in `ops/r6/scaleout/lib.sh` and `ops/r6/pilot/branch_cost_probe.sh` fails closed on any single seed or range overlapping `3000-3059`.
   - Reserved worlds (`90154-90159`) are held out for Gate (d) A-ranking verification and are never admitted as fitting/training worlds.

## 2. File Map

| File | Runs On | Purpose |
| :--- | :--- | :--- |
| `ops/r6/scaleout/lib.sh` | Both VMs (sourced) | Logging, GCS helpers, memory/GPU sampler, `NO_SHUTDOWN=1` VM shutdown helper, `R6_DEFAULT_ARMS="option_c1_gru_gtrxl_w16,option_a1_gru_dt,stateless_v2"`, `guard_sealed_seeds` (`3000-3059`), `validate_vm_scale_design` (`3x5` rule) |
| `ops/r6/scaleout/gpu_queue.sh` | GPU VM (`g2-standard-16`, L4 24 GB / 62 GB RAM) | Resumable `P0 -> P1 -> P2 -> P3 -> P4` training queue across 3 matched arms (`option_c1_gru_gtrxl_w16`, `option_a1_gru_dt`, `stateless_v2`) x 5 paired seeds (`15` runs), 3-group `ACTOR_PARAM_GROUPS`, 6 stability tripwires, GCS sync, `EXIT` trap shutdown |
| `ops/r6/scaleout/cpu_queue.sh` | CPU Spot VM (`anthropocene-trainer-60`, 60 vCPU / 118 GB RAM) | Resumable Contract-14 (`b39ce24 + PR #59`, `SmoothCalendar`, `transport: "binary-v1"`) shard collection, multi-stream search payloads (`resumeContinuation=4`), and 24-world DEV stateful evaluation panel (`2000-2023`, defaulting to `option_c1_gru_gtrxl_w16`, `--episodic-window 16`) |
| `ops/r6/pilot/branch_cost_probe.sh` | CPU VM (never stops VM) | Single-world (`91500`) WP-B paired branch cost + `aFirstMatchesRollout` (`h_t` & `W=16` episodic ring-buffer parity) + `binary-v1` (`0x414E5436`) vs JSON throughput & byte-exact `float32` parity probe |

## 3. Locked Contract & Pipeline Constants

| Parameter | Value |
| :--- | :--- |
| GCS Root | `gs://anthropocene-rl-datasets-508912/model9/r6/` |
| Contract / Schemas | Contract `14`, AgentObservation `33`, Action `13`, Observation/Env/Replay `14`, Privileged v2 (`9` families / `71` rows, active `Sailing` + `FoodPreservation`), Registry `2` |
| Save / Resume | `SaveCodec = "ANTHROPOCENE-16"`, `resumeContinuation = 4` (persisting `RecurrentStateTable` [`36,257 B`/camp default C1 `W=16`, `3,457 B`/camp A1 `W=0`] + `model_digest` at every decision boundary) |
| IPC Transport | `transport: "binary-v1"` (`0x414E5436` little-endian tensor slab; live Gate 1 verified `0.0` float32 diff, `11.92x` smaller JSON headers, `5.12x` faster decode; optional CSR-packing of `16.46x`-sparse `activities [448, 84]`) with JSON-lines fallback (`R6_TRANSPORT=json`) |
| Opening Profile | `AnnualLandFoodOpeningConfig` + PR `#59` (`SmoothCalendar`, `EpisodeHorizonYears=400..1000`, `EpisodeDecisionLimit=256`) |
| Shards & Chunking | `model9-r6-trajectory-shard-v1` (`episodes.npy`, CSR-packed `activities[14x32x84]`, `16.46x` live sparsity), R2D2 burn-in (`T_burn=8..16`, `T_train=16..32` for `L > 64`) |
| Actor Optimizer | `ACTOR_PARAM_GROUPS = ("encoder", "gru", "heads")` at `1e-6 / 1e-5 / 3e-5` (`episodic_attn.*` classified in `"gru"`, `b_g`/norms exempt from weight decay), `wd=1e-4`, `warmup_steps=12`, rollback-safe transactional k3 KL (`target_kl=0.02`) |
| World Partitions | Fit: `90100-90153,90160-90165` (60); Cal: `90180-90199` (20); Reserved: `90154-90159` (6); Dev Panel: `2000-2023` (24 of `2000-2059`); Sealed Confirmation: `3000-3059` (60, **SEALED**) |

## 4. Exact Operator Commands

### 4.1 Dry-Run Validation (No GPU / No Bridge / No Shutdown)

```bash
DRY_RUN=1 NO_SHUTDOWN=1 bash ops/r6/scaleout/gpu_queue.sh
DRY_RUN=1 NO_SHUTDOWN=1 REQUIRE_SPOT=0 bash ops/r6/scaleout/cpu_queue.sh
DRY_RUN=1 WORLD=91500 bash ops/r6/pilot/branch_cost_probe.sh
```

### 4.2 GPU VM Scale-Out (`P0 -> P4`, 3 Arms x 5 Paired Seeds)

```bash
R=~/r6gpu; SHA=<sha7>
mkdir -p "$R/scaleout"
CODE="$R/code-$SHA/rl" ATTEMPT_ID="r6-scaleout-c1" \
  setsid nohup bash "$R/code-$SHA/rl/ops/r6/scaleout/gpu_queue.sh" \
  > "$R/scaleout/queue.out" 2>&1 < /dev/null &
```

Keep VM running while debugging:

```bash
NO_SHUTDOWN=1 CODE="$R/code-$SHA/rl" bash "$R/code-$SHA/rl/ops/r6/scaleout/gpu_queue.sh"
```

Incremental P4 PPO bring-up (`Q9`) is controlled via `P4_MODE`:
- `P4_MODE=gae` — pure continuous-time GAE + dormant-gap bridging + retry edge (`gamma=lambda=1`)
- `P4_MODE=wp_a1` — enables Causal Stage-by-Stage Q-Prop (`+eta_m grad E_m`, D7 variance gate `>= 0.25`)
- `P4_MODE=wp_c` (default for full campaign) — adds WP-B `shared_a` paired branching + online Stage-2 A refit

### 4.3 CPU Spot VM Queue (Collection, Search & 24-World DEV Panel)

```bash
mkdir -p ~/r6/scaleout
CODE=~/code/r6s/rl ATTEMPT_ID=r6-scaleout-c1 R6_TRANSPORT=binary-v1 \
  setsid nohup bash ~/code/r6s/rl/ops/r6/scaleout/cpu_queue.sh \
  > ~/r6/scaleout/queue.out 2>&1 < /dev/null &
```

- Installs a single duplicate-safe `@reboot` relaunch line tagged `# r6-scaleout-cpu-queue` (removed automatically when `DONE` is written).
- On Spot preemption, interrupted collection/search tasks resume from their newest `resumeContinuation=4` decision-boundary checkpoint (restoring both `SaveCodec` `"ANTHROPOCENE-16"` world state and `RecurrentStateTable` with `model_digest`, causal `W=16` episodic ring buffers, and `activeCampIds | dormantCampIds` parity checks).

### 4.4 Single-World WP-B Branch Cost & `binary-v1` Parity Probe

```bash
SHA=<sha7> CKPT=~/r6/scaleout/p3/option_c1_gru_gtrxl_w16/seed-0/composed.pt WORLD=91500 \
  setsid nohup bash ~/code/r6s/rl/ops/r6/pilot/branch_cost_probe.sh \
  > ~/r6/branch-cost.out 2>&1 < /dev/null &
```

Verifies:
1. `rolloutsIdentical=true` across `off`, `uniform`, and `adaptive` WP-B runs (`shared_a` optimization).
2. `aFirstMatchesRollout=true` with recurrent & episodic state parity (`atol=0.0` CPU / `1e-6` CUDA) across `actor_h`, `task_critic_h`, `cost_feas_h`, `cost_guard_h`, and Option C1 `W=16` ring buffers (`episodic_buf`, `episodic_valid`, `task_critic_episodic_buf`, `task_critic_episodic_valid`; `36,257 B`/camp C1 vs `3,457 B`/camp A1 with `EPISODIC_WINDOW=0`).
3. Byte-exact `float32` equivalence (`0.0` diff) and decode speedup (`5.12x` baseline) of `transport: "binary-v1"` (`0x414E5436`) vs JSON-lines.

## 5. Host RAM & Disk Sizing

Because `model9-r6-trajectory-shard-v1` stores `activities[14x32x84]` in CSR-packed active-row format (`16.46x` live sparsity, ~5.2 GB for 60 worlds), steady host RSS on the 62 GB L4 GPU VM stays **< 25 GB** during `P0-P4`, leaving ample headroom for `JOBS=1` training with `T_burn=8..16, T_train=16..32` R2D2 chunks, Option C1 `W=16` episodic buffers (`~7.75 MiB` @ `16x14` WP-B branches), and `memwatch.csv` telemetry. Both queues require `MIN_DISK_GB=40` free before starting.

## 6. Six Mandatory Stability Tripwires (`r6_stability`)

All GPU training stages log the 6 unified `r6_stability` tripwires every `LOG_EVERY` steps / `10` PPO updates:
1. **GRU Gate Saturation:** `>25%` (3 consecutive checks) warn / `>70%` abort.
2. **GRU Hidden RMS Norm & Decay Health:** outside `[0.1, 8.0]` or non-finite triggers immediate transactional rollback (weights + buffers + AdamW state).
3. **Attention Entropy Collapse:** any head normalized attention entropy `< 0.05` warns.
4. **Dormant Neurons & Effective Rank (`srank`):** dormant SwiGLU/adapter units `>20%` or `srank` drop `>50%` from P1 baseline warns.
5. **HL-Gauss Boundary-Bin Saturation:** `< 0.1%` hard P2 gate; `> 0.5%` warn / `> 2.0%` abort in P4 PPO.
6. **Temporal Memory Utility Gate (Astra §41):** primary `option_c1_gru_gtrxl_w16` (and paired `option_a1_gru_dt`) must outperform matched `stateless_v2` across the 5-seed VM panel before scale-out promotion.
