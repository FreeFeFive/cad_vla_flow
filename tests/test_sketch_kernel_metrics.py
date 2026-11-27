"""Numerical acceptance must precede (and be independent of) CAD quality."""
import json
import hashlib
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import pytest

from minimal_cad.sketch_kernel_metrics import measure_isolated_booleans


class Shape:
    def __init__(self, name, volume, operation, valid=True, bounds=None, membership=None):
        self.name, self.Volume, self.operation, self.valid = name, volume, operation, valid
        self.used = False
        self.Solids = [self] if volume else []
        self.bounds = bounds or {"p": (0, 0, 0, 10, 1, 1), "g": (3, 0, 0, 15, 1, 1),
                                 "c": (-3, 0, 0, -1, 1, 1)}.get(name, (0, 0, 0, volume, 1, 1))
        self.BoundBox = SimpleNamespace(**dict(zip(
            ("XMin", "YMin", "ZMin", "XMax", "YMax", "ZMax"), self.bounds)))
        self.CenterOfMass = SimpleNamespace(**dict(zip(("x", "y", "z"),
            ((self.bounds[i] + self.bounds[i + 3]) / 2 for i in range(3)))))
        self.Vertexes = [SimpleNamespace(Point=(x, y, z)) for x in (self.bounds[0], self.bounds[3])
                         for y in (self.bounds[1], self.bounds[4]) for z in (self.bounds[2], self.bounds[5])]
        self.membership = membership

    def isNull(self):
        return False

    def isValid(self):
        return self.valid

    def apply(self, other, method, tolerance):
        assert not self.used and not other.used, "Boolean reused an input shape"
        self.used = other.used = True
        volume, valid = self.operation(self.name, other.name, method, tolerance)
        if method == "fuse":
            bounds = tuple(min(self.bounds[i], other.bounds[i]) for i in range(3)) + tuple(
                max(self.bounds[i], other.bounds[i]) for i in range(3, 6))
            return Shape("output", volume, self.operation, valid, bounds=bounds,
                         membership=lambda point, tolerance, boundary:
                         self.isInside(point, tolerance, boundary)
                         or other.isInside(point, tolerance, boundary))
        return Shape("output", volume, self.operation, valid)

    def cut(self, other, tolerance=0.0):
        return self.apply(other, "cut", tolerance)

    def common(self, other, tolerance=0.0):
        return self.apply(other, "common", tolerance)

    def fuse(self, other, tolerance=0.0):
        return self.apply(other, "fuse", tolerance)

    def isInside(self, point, tolerance, boundary):
        if self.membership is not None:
            return self.membership(point, tolerance, boundary)
        values = point if isinstance(point, tuple) else (point.x, point.y, point.z)
        if boundary:
            return all(self.bounds[i] - tolerance <= values[i] <= self.bounds[i + 3] + tolerance
                       for i in range(3))
        return all(self.bounds[i] < values[i] < self.bounds[i + 3] for i in range(3))


def factories(mode):
    def operation(a, b, method, tolerance):
        if method == "fuse":
            return 15.0, mode != "invalid"
        if "c" in (a, b):
            if mode == "lower_bound":
                return (0.0 if method == "cut" else 8.0), True
            return (2.0 if method == "cut" else 0.0), True
        value = 7.0 if method == "common" else (3.0 if a == "p" else 5.0)
        if mode == "invalid" or (mode == "second" and tolerance == 0):
            return value, False
        if mode == "nonconserving" and method == "cut":
            return value + 1, True
        return value, True
    return tuple((lambda name=name, volume=volume: Shape(name, volume, operation))
                 for name, volume in (("p", 10), ("g", 12), ("c", 8 if mode == "lower_bound" else 2)))


def test_default_valid_result_stops_without_searching_for_better_quality():
    result = measure_isolated_booleans(*factories("valid"))
    assert result["kernel_metric_available"] is True
    assert result["kernel_fuzzy_tolerance_mm"] == 0
    assert result["kernel_symmetric_difference_volume"] == 8
    assert len(result["kernel_boolean_validation"]["attempts"]) == 1
    assert result["kernel_boolean_validation"]["common_current_containment_proof"]["verified"] is False


def test_first_valid_conserving_fixed_tolerance_wins():
    result = measure_isolated_booleans(*factories("second"))
    assert result["kernel_metric_available"] is True
    assert result["kernel_fuzzy_tolerance_mm"] == 1e-6
    assert [a["fuzzy_tolerance_mm"] for a in result["kernel_boolean_validation"]["attempts"]] == [0, 1e-6]


@pytest.mark.parametrize("mode", ["invalid", "nonconserving", "lower_bound"])
def test_invalid_nonconserving_or_impossible_overlap_fails_closed(mode):
    result = measure_isolated_booleans(*factories(mode))
    assert result["kernel_metric_available"] is False
    assert "kernel_symmetric_difference_volume" not in result
    assert result["kernel_boolean_validation"]["selected_attempt"] is None
    assert len(result["kernel_boolean_validation"]["attempts"]) == 3


def coupled_failure_factories(mode="overlap"):
    """Simulate OCCT's mutually conserving, false-disjoint cut/common bug."""
    def operation(a, b, method, tolerance):
        volumes = {"p": 10.0, "g": 12.0, "c": 2.0}
        if "c" in (a, b):
            return (0.0 if method == "common" else volumes[a]), True
        if method == "common":
            return 0.0, True
        if method == "cut":
            return volumes[a], True
        if mode == "reverse_disagrees" and a == "g":
            return 16.0, True
        return (22.0 if mode == "honest_disjoint" else 15.0), mode != "invalid_union"

    class UnionShape(Shape):
        def fuse(self, other, tolerance=0.0):
            result = super().fuse(other, tolerance)
            if mode == "wrong_union_bounds":
                result.BoundBox.XMax += 1
            if mode == "wrong_union_membership":
                result.membership = lambda point, tolerance, boundary: False
            if mode == "wrong_boundary_membership":
                original = result.membership
                result.membership = lambda point, tolerance, boundary: (
                    False if boundary else original(point, tolerance, boundary))
            return result

    separated = mode in {"honest_disjoint", "invented_overlap"}
    right_bounds = (20, 0, 0, 32, 1, 1) if separated else (3, 0, 0, 15, 1, 1)
    return (lambda: UnionShape("p", 10, operation),
            lambda: UnionShape("g", 12, operation, bounds=right_bounds),
            lambda: UnionShape("c", 2, operation))


def test_coupled_false_disjoint_measurement_requires_independent_union_evidence():
    result = measure_isolated_booleans(*coupled_failure_factories())
    assert result["kernel_metric_available"] is True
    assert result["kernel_measurement_source"] == "validated_union_volume_identity"
    assert result["kernel_symmetric_difference_volume"] == 8
    assert result["kernel_volume_iou"] == pytest.approx(7 / 15)
    audit = result["kernel_boolean_validation"]
    assert len(audit["attempts"]) == 1
    attempt = audit["attempts"][0]
    assert attempt["raw_measurement"]["intersection"]["volume"] == 0
    assert attempt["raw_checks"]["lhs_volume_conservation"]
    assert attempt["union_repair_audit"]["membership"]["overlap_inside"] > 0
    assert attempt["union_repair_audit"]["membership"]["union_membership_mismatch"] == 0


@pytest.mark.parametrize("mode", ["invalid_union", "reverse_disagrees", "wrong_union_bounds",
                                  "wrong_union_membership", "wrong_boundary_membership", "invented_overlap"])
def test_missing_or_contradictory_union_evidence_fails_closed(mode):
    result = measure_isolated_booleans(*coupled_failure_factories(mode))
    assert result["kernel_metric_available"] is False
    assert "kernel_symmetric_difference_volume" not in result
    assert result["kernel_boolean_validation"]["selected_attempt"] is None


def test_real_disjoint_union_remains_disjoint_without_repair():
    result = measure_isolated_booleans(*coupled_failure_factories("honest_disjoint"))
    assert result["kernel_metric_available"] is True
    assert result["kernel_measurement_source"] == "direct_cut_common_with_union_check"
    assert result["kernel_volume_iou"] == 0
    assert result["kernel_symmetric_difference_volume"] == 22


FREECAD = Path('/usr/lib/freecad/bin/freecadcmd-python3')
RUN = Path('/home/amax/LFM/cad_vla_flow_runs/cad_sketch_smoke_20260914_v1')
PREDICTED = RUN / 'cad_v2/train/row_0007/candidate_00/executor/step_0000/prediction/result.step'
TARGET = RUN / 'panel/train_07_mixed_12_hole/target.step'
CURRENT = Path('/data1/LFM_data/fusion_dataset/fusion_dataset/r1.0.1/reconstruction/128043_30303218_0000_0001.step')
NATIVE = Path('/data1/LFM_data/fusion_dataset/fusion_dataset/r1.0.1/reconstruction')
NATIVE_PREFIX = '96269_56363b24_0000_'
NATIVE_STEPS = [NATIVE / (NATIVE_PREFIX + value + '.step') for value in ('0001', '0003', '0005')]
ORACLE = Path('/data1/LFM_data/cad_vla_flow_runs/cad_autonomous_fiveview_dagger3_dualgpu_smoke_20261016_v3/round02_audit_gpu0/oracle/train_00000/view_00/step_01/executor/step_0000/prediction/result.step')
ORACLE_CURRENT = Path('/data1/LFM_data/cad_vla_flow_runs/cad_autonomous_fiveview_dagger3_dualgpu_smoke_20261016_v3/round02_collect_gpu0/train_00000/view_00/step_00_train_0000/cad/executor/step_0000/prediction/result.step')


def run_worker(tmp_path, body):
    from minimal_cad import sketch_kernel_metrics
    worker = Path(sketch_kernel_metrics.__file__).read_text()
    script = tmp_path / "independent_boolean_regression.py"
    script.write_text(worker + "\n" + body)
    completed = subprocess.run([str(FREECAD), str(script)], capture_output=True, text=True, timeout=90)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "Exception while processing file" not in completed.stdout + completed.stderr, completed.stdout + completed.stderr
    return completed


@pytest.mark.skipif(not FREECAD.is_file() or not all(path.is_file() for path in NATIVE_STEPS),
                    reason="server FreeCAD and preserved native overlapping GT STEP artifacts required")
def test_native_gt_false_disjoint_boolean_is_detected_and_measured_independently(tmp_path):
    original = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in NATIVE_STEPS}
    payload = dict(result=str(NATIVE_STEPS[1]), target=str(NATIVE_STEPS[2]),
                   current=str(NATIVE_STEPS[0]), output=str(tmp_path / "audit.json"))
    run_worker(tmp_path, "measure_paths(json.loads(" + repr(json.dumps(payload)) + "))\n")
    result = json.loads((tmp_path / "audit.json").read_text())
    assert result["kernel_metric_available"] is True
    assert result["kernel_measurement_source"] == "validated_union_volume_identity"
    assert result["kernel_symmetric_difference_volume"] == pytest.approx(43437.498645633, abs=1e-6)
    assert result["kernel_volume_iou"] == pytest.approx(82048.60855286232 / 125486.1071984953, abs=1e-9)
    attempt = result["kernel_boolean_validation"]["attempts"][0]
    assert attempt["raw_measurement"]["intersection"]["volume"] == 0
    assert attempt["union_repair_audit"]["membership"]["overlap_inside"] > 0
    assert original == {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in original}


@pytest.mark.skipif(not FREECAD.is_file() or not ORACLE.is_file() or not ORACLE_CURRENT.is_file()
                    or not NATIVE_STEPS[2].is_file(), reason="preserved real DAgger oracle artifacts required")
def test_actual_oracle_union_repair_keeps_raw_evidence_and_original_geometry(tmp_path):
    paths = [ORACLE, NATIVE_STEPS[2], ORACLE_CURRENT]
    original = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    payload = dict(result=str(paths[0]), target=str(paths[1]), current=str(paths[2]),
                   output=str(tmp_path / "audit.json"))
    run_worker(tmp_path, "measure_paths(json.loads(" + repr(json.dumps(payload)) + "))\n")
    result = json.loads((tmp_path / "audit.json").read_text())
    assert result["kernel_metric_available"] is True
    assert result["kernel_measurement_source"] == "validated_union_volume_identity"
    assert result["kernel_symmetric_difference_rel_change"] == pytest.approx(.13330591750894552, abs=1e-7)
    assert result["kernel_volume_iou"] > .94
    assert result["kernel_boolean_validation"]["attempts"][0]["raw_measurement"]["intersection"]["volume"] == 0
    assert original == {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in original}


@pytest.mark.skipif(not FREECAD.is_file() or not PREDICTED.is_file() or not TARGET.is_file() or not CURRENT.is_file(),
                    reason="server FreeCAD and preserved mixed-hole regression STEP artifacts required")
def test_real_mixed_hole_case_fresh_measurements_repeat_and_reject_raw_boolean(tmp_path):
    paths = {"result": str(PREDICTED), "target": str(TARGET), "current": str(CURRENT)}
    # Distinct FreeCAD processes independently reconstruct all inputs.
    results = []
    for index in range(2):
        folder = tmp_path / str(index)
        folder.mkdir()
        payload = dict(paths, output=str(folder / "audit.json"))
        run_worker(folder, "measure_paths(json.loads(" + repr(json.dumps(payload)) + "))\n")
        results.append(json.loads((folder / "audit.json").read_text()))
    for result in results:
        assert result["kernel_metric_available"] is True
        assert result["kernel_fuzzy_tolerance_mm"] == 1e-5
        assert result["kernel_symmetric_difference_volume"] == pytest.approx(.1888943695234, abs=1e-7)
        assert result["kernel_volume_iou"] > .99
        audit = result["kernel_boolean_validation"]
        assert audit["common_current_containment_proof"]["verified"] is True
        assert audit["attempts"][0]["checks"]["rhs_only_valid"] is False
        assert audit["attempts"][0]["checks"]["proven_common_lower_bound"] is False
        assert all(audit["attempts"][-1]["checks"].values())
    assert results[0] == results[1]


@pytest.mark.skipif(not FREECAD.is_file(), reason="FreeCAD unavailable")
def test_fixed_maximum_tolerance_cannot_merge_separated_solids(tmp_path):
    output = tmp_path / "separated.json"
    body = """
import FreeCAD as App
import Part
left=lambda: Part.makeBox(1,1,1)
right=lambda: Part.makeBox(1,1,1,App.Vector(1.0001,0,0))
attempt=_attempt(left,right,1.0,1.0,1e-5,1e-6)
assert attempt['accepted']
assert attempt['intersection']['volume']==0
assert abs(attempt['lhs_only']['volume']-1)<1e-10 and abs(attempt['rhs_only']['volume']-1)<1e-10
equal=_attempt(left,left,1.0,1.0,0.0,1e-6)
assert equal['accepted'] and equal['lhs_only']['volume']==0 and equal['rhs_only']['volume']==0
"""
    body += "with open(" + repr(str(output)) + ", 'w') as stream: json.dump(attempt,stream)\n"
    run_worker(tmp_path, body)
    assert json.loads(output.read_text())["intersection"]["volume"] == 0


@pytest.mark.skipif(not FREECAD.is_file() or not PREDICTED.is_file() or not TARGET.is_file() or not CURRENT.is_file(),
                    reason="server FreeCAD and preserved mixed-hole regression STEP artifacts required")
def test_executor_preserves_raw_failure_and_publishes_validated_measurement(tmp_path):
    from minimal_cad.sketch_executor import SketchFreeCADExecutor

    original = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in (PREDICTED, TARGET, CURRENT)}
    copied = tmp_path / "result.step"
    shutil.copyfile(PREDICTED, copied)
    executor = SketchFreeCADExecutor(freecad_cmd=str(FREECAD), timeout=60)
    metrics = executor._kernel_difference_metrics(copied, TARGET, CURRENT)
    assert metrics["kernel_raw_direct_measurement"]["kernel_symmetric_difference_volume"] > 150
    assert metrics["kernel_metric_available"] is True
    assert metrics["kernel_symmetric_difference_volume"] == pytest.approx(.1888943695234, abs=1e-7)
    assert metrics["kernel_boolean_validation"]["selected_attempt"] == 2
    assert (tmp_path / "kernel_boolean_audit.json").is_file()
    assert original == {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in original}
    assert hashlib.sha256(copied.read_bytes()).hexdigest() == original[PREDICTED]
