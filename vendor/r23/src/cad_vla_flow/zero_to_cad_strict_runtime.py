"""Strict Zero-to-CAD runtime with an explicit executable workplane frame.

The upstream ``zero_to_cad.trace.v1`` records only the symbolic workplane name
(``XY``/``XZ``/``YZ``).  That is insufficient for Profile supervision because
CadQuery also permits translated and otherwise transformed workplanes.  This
module deliberately lives in CAD-VLA-FLOW and subclasses the real upstream
tracer, while recording the actual ``receiver.plane`` used by every feature.

No frame is inferred from a plane name.  If the runtime frame cannot be read
and validated, tracing fails closed and the sample is quarantined by the
exporter.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable

from cad_foundation.data.zero_to_cad_runtime import (
    ZeroToCADTracer,
    extract_solids,
    instrument_source,
)


STRICT_TRACE_SCHEMA = "cad_vla_flow.zero_to_cad.strict_trace.v1"
WORKPLANE_FRAME_SCHEMA = "cad_vla_flow.zero_to_cad.workplane_frame.v1"
SOURCE_HASH_CONTRACT = "utf8_exact_source_text_v1"


class StrictWorkplaneFrameError(ValueError):
    """The CadQuery runtime did not expose an exact, rigid workplane frame."""


def cadquery_source_sha256(source: str) -> str:
    """Hash the exact decoded program text used by ``compile``.

    The exporter has already decoded the official binary/base64 field to a
    Python string.  No newline or Unicode normalization is applied: changing
    even one source byte invalidates a cached trace.
    """

    return hashlib.sha256(str(source).encode("utf-8")).hexdigest()


def _vector3(value: Any, *, field: str) -> tuple[float, float, float]:
    if value is None:
        raise StrictWorkplaneFrameError(f"missing workplane {field}")
    if hasattr(value, "toTuple"):
        value = value.toTuple()
    elif all(hasattr(value, name) for name in ("x", "y", "z")):
        value = (value.x, value.y, value.z)
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise StrictWorkplaneFrameError(
            f"workplane {field} must be a three-dimensional vector"
        )
    parsed = tuple(float(component) for component in value)
    if not all(math.isfinite(component) for component in parsed):
        raise StrictWorkplaneFrameError(f"workplane {field} is non-finite")
    return parsed  # type: ignore[return-value]


def _dot(left: Iterable[float], right: Iterable[float]) -> float:
    return sum(a * b for a, b in zip(left, right, strict=True))


def _cross(
    left: tuple[float, float, float], right: tuple[float, float, float]
) -> tuple[float, float, float]:
    return (
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    )


def _payload(value: tuple[float, float, float]) -> dict[str, float]:
    return {"x": value[0], "y": value[1], "z": value[2]}


def capture_workplane_frame(receiver: Any) -> dict[str, Any]:
    """Read and validate the exact CadQuery workplane used by a feature."""

    plane = getattr(receiver, "plane", None)
    if plane is None:
        raise StrictWorkplaneFrameError(
            "feature receiver has no CadQuery plane; frame inference is forbidden"
        )
    origin = _vector3(getattr(plane, "origin", None), field="origin")
    axis_u = _vector3(getattr(plane, "xDir", None), field="xDir")
    axis_v = _vector3(getattr(plane, "yDir", None), field="yDir")
    normal = _vector3(
        getattr(plane, "zDir", getattr(plane, "normal", None)),
        field="zDir",
    )
    axes = {"x_axis": axis_u, "y_axis": axis_v, "normal": normal}
    for name, axis in axes.items():
        length = math.sqrt(_dot(axis, axis))
        if not math.isclose(length, 1.0, rel_tol=0.0, abs_tol=1.0e-9):
            raise StrictWorkplaneFrameError(
                f"workplane {name} is not unit length: {length:.17g}"
            )
    for left_name, right_name in (
        ("x_axis", "y_axis"),
        ("x_axis", "normal"),
        ("y_axis", "normal"),
    ):
        product = _dot(axes[left_name], axes[right_name])
        if not math.isclose(product, 0.0, rel_tol=0.0, abs_tol=1.0e-9):
            raise StrictWorkplaneFrameError(
                f"workplane {left_name}/{right_name} are not orthogonal: {product:.17g}"
            )
    handedness = _dot(_cross(axis_u, axis_v), normal)
    if not math.isclose(handedness, 1.0, rel_tol=0.0, abs_tol=1.0e-9):
        raise StrictWorkplaneFrameError(
            f"workplane frame is not right-handed: {handedness:.17g}"
        )
    return {
        "schema": WORKPLANE_FRAME_SCHEMA,
        "units": "mm",
        "origin": _payload(origin),
        "x_axis": _payload(axis_u),
        "y_axis": _payload(axis_v),
        "normal": _payload(normal),
        "capture_source": "cadquery_feature_receiver.plane",
        "inferred": False,
    }


class StrictZeroToCADTracer(ZeroToCADTracer):
    """Upstream executable tracer plus a mandatory exact workplane frame."""

    def _record_feature(self, *, receiver: Any, **kwargs: Any) -> None:
        method = str(kwargs.get("method") or "")
        frame: dict[str, Any] | None = None
        frame_error: StrictWorkplaneFrameError | None = None
        try:
            frame = capture_workplane_frame(receiver)
        except StrictWorkplaneFrameError as exc:
            frame_error = exc
            # Only actions admitted by the current Profile adapter require a
            # workplane.  A primitive/boolean history event may legitimately
            # be a Shape receiver; losing the entire episode would also lose
            # exact later Profile transitions.  The absence is explicit and
            # never inferred.
            if method in {"extrude", "cutBlind"}:
                raise
        event_count = len(self.events)
        super()._record_feature(receiver=receiver, **kwargs)
        if len(self.events) != event_count + 1:
            raise RuntimeError("upstream tracer did not append exactly one feature event")
        params = self.events[-1].setdefault("params", {})
        if frame is not None:
            params["workplane_frame"] = frame
        else:
            params["workplane_frame_status"] = {
                "schema": "cad_vla_flow.zero_to_cad.workplane_frame_status.v1",
                "status": "not_required_for_non_profile_history_feature",
                "availability": "unavailable",
                "error": str(frame_error),
                "inferred": False,
            }

    def finalize(
        self,
        result: Any,
        *,
        expected_num_faces: int | None,
        source_metadata: dict[str, Any],
    ) -> dict[str, Any]:
        trace = super().finalize(
            result,
            expected_num_faces=expected_num_faces,
            source_metadata=source_metadata,
        )
        for event in trace.get("events") or []:
            frame = ((event.get("params") or {}).get("workplane_frame") or {})
            if (
                str(event.get("action") or "") in {"extrude", "cutBlind"}
                and frame.get("schema") != WORKPLANE_FRAME_SCHEMA
            ):
                raise StrictWorkplaneFrameError(
                    f"event {event.get('event_index')} has no strict workplane frame"
                )
        trace["base_trace_schema"] = trace.get("schema")
        trace["schema"] = STRICT_TRACE_SCHEMA
        trace["strict_runtime"] = {
            "schema": "cad_vla_flow.zero_to_cad.strict_runtime_provenance.v1",
            "workplane_frame_schema": WORKPLANE_FRAME_SCHEMA,
            "frame_capture": "runtime_receiver_plane",
            "frame_inference_allowed": False,
            "frame_required_actions": ["cutBlind", "extrude"],
            "non_profile_missing_frame_policy": (
                "explicit_not_required_status_preserve_history"
            ),
            "event_count": len(trace.get("events") or []),
        }
        return trace


def execute_job(job: dict[str, Any]) -> dict[str, Any]:
    """Execute one official Zero-to-CAD program using the strict tracer."""

    source = str(job["source"])
    tracer = StrictZeroToCADTracer(
        sample_id=str(job["sample_id"]),
        split=str(job.get("split", "train")),
        out_root=Path(job["out_root"]),
        point_count=int(job.get("point_count", 4096)),
        tessellation_tolerance=float(job.get("tessellation_tolerance", 0.1)),
        max_entities=int(job.get("max_entities", 256)),
        max_abs_coordinate=float(job.get("max_abs_coordinate", 1.0e6)),
    )
    tree = instrument_source(source)
    namespace: dict[str, Any] = {
        "__name__": "__zero_to_cad_strict_sample__",
        "__file__": f"<zero-to-cad-strict:{job['sample_id']}>",
        "__zcad_trace__": tracer,
    }
    exec(compile(tree, namespace["__file__"], "exec"), namespace, namespace)
    result = namespace.get("result")
    if not extract_solids(result):
        raise RuntimeError("strict Zero-to-CAD program produced no result solid")
    return tracer.finalize(
        result,
        expected_num_faces=job.get("num_faces"),
        source_metadata={
            "cadquery_source_sha256": cadquery_source_sha256(source),
            "cadquery_source_hash_contract": SOURCE_HASH_CONTRACT,
            "cadquery_ops_json": job.get("cadquery_ops_json"),
            "cadquery_ops_count": job.get("cadquery_ops_count"),
            "source_row_index": job.get("source_row_index"),
            "source_file": job.get("source_file"),
            "official_split": str(job.get("split", "train")),
        },
    )


def worker_main(job_path: Path, result_path: Path) -> None:
    job = json.loads(job_path.read_text(encoding="utf-8"))
    try:
        trace = execute_job(job)
        payload: dict[str, Any] = {"ok": True, "trace": trace}
    except Exception as exc:  # worker boundary must serialize every failure
        import traceback

        payload = {
            "ok": False,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }
    result_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = result_path.with_suffix(result_path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False), encoding="utf-8"
    )
    temporary.replace(result_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute one strict Zero-to-CAD trace job.")
    parser.add_argument("--job", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    args = parser.parse_args()
    worker_main(args.job.resolve(), args.result.resolve())


if __name__ == "__main__":
    main()
