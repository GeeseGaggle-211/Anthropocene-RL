"""Verification tests for Round-6 GCP VM scale-out and pilot operational scripts."""

from __future__ import annotations

import os
import stat
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
OPS_R6_DIR = REPO_ROOT / "ops" / "r6"
LIB_SH = OPS_R6_DIR / "scaleout" / "lib.sh"
GPU_QUEUE_SH = OPS_R6_DIR / "scaleout" / "gpu_queue.sh"
CPU_QUEUE_SH = OPS_R6_DIR / "scaleout" / "cpu_queue.sh"
BRANCH_PROBE_SH = OPS_R6_DIR / "pilot" / "branch_cost_probe.sh"
README_MD = OPS_R6_DIR / "README.md"

EXECUTABLE_SCRIPTS = (GPU_QUEUE_SH, CPU_QUEUE_SH, BRANCH_PROBE_SH)
ALL_SHELL_SCRIPTS = (LIB_SH, GPU_QUEUE_SH, CPU_QUEUE_SH, BRANCH_PROBE_SH)


def _run_bash(
    script: str, *, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    return subprocess.run(
        ["bash", "-euo", "pipefail", "-c", script],
        cwd=REPO_ROOT,
        env=merged_env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_required_ops_r6_files_exist_and_executable_bits() -> None:
    for path in (README_MD, *ALL_SHELL_SCRIPTS):
        assert path.is_file(), f"missing required ops/r6 file: {path}"

    for script in EXECUTABLE_SCRIPTS:
        mode = script.stat().st_mode
        assert mode & stat.S_IXUSR, f"script must be user-executable: {script}"
        assert os.access(script, os.X_OK), f"script is not executable: {script}"
        first_line = script.read_text(encoding="utf-8").splitlines()[0]
        assert first_line == "#!/usr/bin/env bash", f"unexpected shebang in {script}"


def test_bash_n_syntax_all_ops_r6_shell_scripts() -> None:
    discovered = sorted(OPS_R6_DIR.rglob("*.sh"))
    assert discovered == sorted(ALL_SHELL_SCRIPTS)
    for script in discovered:
        res = subprocess.run(
            ["bash", "-n", str(script)],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"bash -n failed for {script}:\n{res.stderr}"


@pytest.mark.parametrize(
    "bad_spec",
    [
        "3000",
        "3025",
        "3059",
        "3000-3059",
        "2990-3000",
        "3059-3100",
        "2900-3100",
        "2000-2023,3010",
        "3040..3045",
        "2000 3005",
    ],
)
def test_guard_sealed_seeds_refuses_3000_to_3059(bad_spec: str) -> None:
    res = _run_bash(f'. "{LIB_SH}" && guard_sealed_seeds "{bad_spec}"')
    assert res.returncode != 0, f"expected sealed seed refusal for {bad_spec!r}"
    assert "3000-3059" in res.stderr


@pytest.mark.parametrize(
    "good_spec",
    [
        "2000-2023",
        "2999",
        "3060",
        "90100-90153,90160-90165",
        "90180-90199",
        "91500",
    ],
)
def test_guard_sealed_seeds_allows_unsealed_worlds(good_spec: str) -> None:
    res = _run_bash(f'. "{LIB_SH}" && guard_sealed_seeds "{good_spec}"')
    assert res.returncode == 0, f"unexpected refusal for {good_spec!r}: {res.stderr}"


def test_guard_reserved_seeds_and_transport_validation() -> None:
    bad_res = _run_bash(f'. "{LIB_SH}" && guard_reserved_seeds "90150-90155"')
    assert bad_res.returncode != 0
    assert "90154-90159" in bad_res.stderr

    ok_res = _run_bash(f'. "{LIB_SH}" && guard_reserved_seeds "90100-90153,90160-90165"')
    assert ok_res.returncode == 0

    for transport in ("binary-v1", "json"):
        t_ok = _run_bash(f'. "{LIB_SH}" && r6_validate_transport "{transport}"')
        assert t_ok.returncode == 0
    t_bad = _run_bash(f'. "{LIB_SH}" && r6_validate_transport "grpc-v99"')
    assert t_bad.returncode != 0


def test_validate_vm_scale_design_enforces_3x5_floor() -> None:
    # Default 3 matched arms x 5 paired seeds (15 runs) passes and puts C1 first.
    ok = _run_bash(
        f'. "{LIB_SH}" && printf "%s\\n" "$R6_DEFAULT_ARMS" && '
        'validate_vm_scale_design "$R6_DEFAULT_ARMS" "$R6_DEFAULT_SEEDS"'
    )
    assert ok.returncode == 0
    assert ok.stdout.strip() == "option_c1_gru_gtrxl_w16,option_a1_gru_dt,stateless_v2"
    assert "15 runs" in ok.stderr

    # < 3 arms refused.
    two_arms = _run_bash(
        f'. "{LIB_SH}" && validate_vm_scale_design '
        '"option_c1_gru_gtrxl_w16,option_a1_gru_dt" "0,1,2,3,4"'
    )
    assert two_arms.returncode != 0
    assert "AGENTS.md VM scale floor violated" in two_arms.stderr

    # < 5 seeds refused.
    three_seeds = _run_bash(
        f'. "{LIB_SH}" && validate_vm_scale_design "$R6_DEFAULT_ARMS" "0,1,2"'
    )
    assert three_seeds.returncode != 0
    assert "AGENTS.md VM scale floor violated" in three_seeds.stderr

    # Duplicate seeds refused.
    dup_seeds = _run_bash(
        f'. "{LIB_SH}" && validate_vm_scale_design "$R6_DEFAULT_ARMS" "0,1,2,3,3"'
    )
    assert dup_seeds.returncode != 0
    assert "duplicate optimizer seed" in dup_seeds.stderr

    # Explicit diagnostic subscale override works for 1x1 engineering probe.
    diag = _run_bash(
        f'. "{LIB_SH}" && ALLOW_DIAGNOSTIC_SUBSCALE=1 '
        'validate_vm_scale_design "option_c1_gru_gtrxl_w16" "0"'
    )
    assert diag.returncode == 0


def test_shutdown_vm_respects_no_shutdown_override() -> None:
    res = _run_bash(f'. "{LIB_SH}" && NO_SHUTDOWN=1 shutdown_vm')
    assert res.returncode == 0
    assert "NO_SHUTDOWN=1" in res.stderr


def test_dry_run_queues_and_branch_probe_guards(tmp_path: Path) -> None:
    # 1. GPU queue dry-run passes with default 3x5 scale (C1 + A1 + stateless) and NO_SHUTDOWN=1.
    gpu_work = tmp_path / "gpu_work"
    gpu_ok = subprocess.run(
        ["bash", str(GPU_QUEUE_SH)],
        cwd=REPO_ROOT,
        env={
            **os.environ,
            "DRY_RUN": "1",
            "NO_SHUTDOWN": "1",
            "WORK": str(gpu_work),
            "DATA": str(tmp_path / "gpu_data"),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert gpu_ok.returncode == 0, gpu_ok.stderr
    assert "15 runs" in gpu_ok.stderr
    assert "r6_normalizer" in gpu_ok.stderr
    assert "r6_training ppo" in gpu_ok.stderr
    assert "--arm option_c1_gru_gtrxl_w16 --seed 0 --episodic-window 16" in gpu_ok.stderr
    assert "--arm option_a1_gru_dt --seed 0 --episodic-window 0" in gpu_ok.stderr
    assert "--arm stateless_v2 --seed 0 --no-gru --episodic-window 0" in gpu_ok.stderr

    # GPU queue refuses sealed confirmation seeds even in DRY_RUN.
    gpu_sealed = subprocess.run(
        ["bash", str(GPU_QUEUE_SH)],
        cwd=REPO_ROOT,
        env={
            **os.environ,
            "DRY_RUN": "1",
            "NO_SHUTDOWN": "1",
            "WORK": str(tmp_path / "gpu_sealed"),
            "DATA": str(tmp_path / "gpu_data"),
            "FIT_WORLDS": "3000-3010",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert gpu_sealed.returncode != 0
    assert "3000-3059" in gpu_sealed.stderr

    # 2. CPU queue dry-run passes with binary-v1, Option C1 W=16 panel, and NO_SHUTDOWN=1.
    cpu_ok = subprocess.run(
        ["bash", str(CPU_QUEUE_SH)],
        cwd=REPO_ROOT,
        env={
            **os.environ,
            "DRY_RUN": "1",
            "NO_SHUTDOWN": "1",
            "WORK": str(tmp_path / "cpu_work"),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert cpu_ok.returncode == 0, cpu_ok.stderr
    assert "binary-v1" in cpu_ok.stderr
    assert "r6_eval panel" in cpu_ok.stderr
    assert "--arm option_c1_gru_gtrxl_w16 --episodic-window 16" in cpu_ok.stderr

    # CPU queue refuses sealed confirmation worlds on DEV panel.
    cpu_sealed = subprocess.run(
        ["bash", str(CPU_QUEUE_SH)],
        cwd=REPO_ROOT,
        env={
            **os.environ,
            "DRY_RUN": "1",
            "NO_SHUTDOWN": "1",
            "WORK": str(tmp_path / "cpu_sealed"),
            "PANEL_WORLDS": "3000-3023",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert cpu_sealed.returncode != 0
    assert "3000-3059" in cpu_sealed.stderr

    # 3. branch_cost_probe.sh dry-run defaults to C1 W=16 on 91500 and refuses 3000/3059/90155.
    probe_ok = subprocess.run(
        ["bash", str(BRANCH_PROBE_SH)],
        cwd=REPO_ROOT,
        env={
            **os.environ,
            "DRY_RUN": "1",
            "WORLD": "91500",
            "OUT": str(tmp_path / "probe_out"),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert probe_ok.returncode == 0, probe_ok.stderr
    assert "aFirstMatchesRollout" in probe_ok.stderr
    assert "episodic_window=16" in probe_ok.stderr

    for bad_world in ("3000", "3059", "90155"):
        probe_bad = subprocess.run(
            ["bash", str(BRANCH_PROBE_SH)],
            cwd=REPO_ROOT,
            env={
                **os.environ,
                "DRY_RUN": "1",
                "WORLD": bad_world,
                "OUT": str(tmp_path / f"probe_bad_{bad_world}"),
            },
            capture_output=True,
            text=True,
            check=False,
        )
        assert probe_bad.returncode != 0, f"branch_cost_probe.sh failed to reject WORLD={bad_world}"


def test_required_normative_contract_references() -> None:
    readme = README_MD.read_text(encoding="utf-8")
    lib_txt = LIB_SH.read_text(encoding="utf-8")
    gpu_txt = GPU_QUEUE_SH.read_text(encoding="utf-8")
    cpu_txt = CPU_QUEUE_SH.read_text(encoding="utf-8")
    probe_txt = BRANCH_PROBE_SH.read_text(encoding="utf-8")

    # GCS bucket, sealed seeds, 3-arm x 5-seed ablation, and AGENTS.md compliance.
    assert "gs://anthropocene-rl-datasets-508912/model9/r6" in readme
    assert "gs://anthropocene-rl-datasets-508912/model9/r6" in lib_txt
    for arm in ("option_c1_gru_gtrxl_w16", "option_a1_gru_dt", "stateless_v2"):
        assert arm in readme
        assert arm in lib_txt
        assert arm in gpu_txt
    assert "--episodic-window 16" in gpu_txt
    assert "--episodic-window 0" in gpu_txt
    assert "--no-gru --episodic-window 0" in gpu_txt
    assert "3000-3059" in readme
    assert "R6_SEALED_SEEDS" in lib_txt
    assert "NO_SHUTDOWN" in lib_txt
    assert "sudo -n shutdown -h now" in lib_txt

    # EXIT traps on scale-out queues, NOT on interactive branch_cost_probe.sh.
    assert "trap finish EXIT" in gpu_txt
    assert "shutdown_vm" in gpu_txt
    assert "trap finish EXIT" in cpu_txt
    assert "shutdown_vm" in cpu_txt
    assert "shutdown_vm" not in probe_txt

    # resumeContinuation=4, RecurrentStateTable, binary-v1 (0x414E5436), and ACTOR_PARAM_GROUPS.
    assert "R6_RESUME_CONTINUATION" in lib_txt
    assert "binary-v1" in lib_txt
    assert "0x414E5436" in lib_txt
    assert "encoder:1e-6,gru:1e-5,heads:3e-5" in lib_txt
    assert "resumeContinuation" in gpu_txt
    assert "RecurrentStateTable" in gpu_txt
    assert "resumeContinuation" in cpu_txt
    assert "RecurrentStateTable" in cpu_txt
    assert "aFirstMatchesRollout" in probe_txt
    assert "r6_binary_wire" in probe_txt
    assert "EPISODIC_WINDOW" in probe_txt
