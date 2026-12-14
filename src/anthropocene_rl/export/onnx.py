"""Stateful ONNX export backend for promoted Round-6 actors.

Re-exports the Round-6 stateful ONNX actor exporter and 50-turn variable-``dt``
parity verifier from :mod:`anthropocene_rl.r6.r6_onnx`, while providing
backward-compatible :func:`export_onnx` and :func:`export_actor` entry points.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from anthropocene_rl.r6.r6_model import ElderActorV2
from anthropocene_rl.r6.r6_onnx import (
    DEFAULT_ONNX_OPSET,
    DEFAULT_ONNX_PARITY_TOL,
    ONNX_ACTOR_INPUT_NAMES,
    ONNX_ACTOR_OUTPUT_NAMES,
    R6OnnxActorStepWrapper,
    export_r6_actor_onnx,
    make_dummy_onnx_actor_inputs,
    onnx_actor_input_names,
    onnx_actor_output_names,
    verify_onnx_rollout_parity,
)

__all__ = [
    "DEFAULT_ONNX_OPSET",
    "DEFAULT_ONNX_PARITY_TOL",
    "ONNX_ACTOR_INPUT_NAMES",
    "ONNX_ACTOR_OUTPUT_NAMES",
    "R6OnnxActorStepWrapper",
    "export_actor",
    "export_onnx",
    "export_r6_actor_onnx",
    "make_dummy_onnx_actor_inputs",
    "onnx_actor_input_names",
    "onnx_actor_output_names",
    "verify_onnx_rollout_parity",
]


def export_onnx(
    actor: Any,
    output_path: Path | str,
    *,
    opset_version: int = DEFAULT_ONNX_OPSET,
) -> dict[str, Any]:
    """Export a supported actor model to ONNX, delegating ``ElderActorV2`` to ``r6_onnx``."""
    if isinstance(actor, ElderActorV2):
        return export_r6_actor_onnx(actor, output_path, opset_version=opset_version)
    raise TypeError(
        f"export_onnx currently supports ElderActorV2; got unsupported actor {type(actor).__name__}"
    )


def export_actor(
    actor: ElderActorV2 | None = None,
    output_path: Path | str | None = None,
    *,
    opset_version: int = DEFAULT_ONNX_OPSET,
) -> dict[str, Any]:
    """Export a promoted actor to ONNX (delegates to :func:`export_r6_actor_onnx`)."""
    if actor is None or output_path is None:
        raise ValueError("export_actor requires both an ElderActorV2 instance and an output_path")
    return export_onnx(actor, output_path, opset_version=opset_version)
