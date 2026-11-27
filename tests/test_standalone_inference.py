"""Protect input geometry, language contracts and target-free CAD execution."""

from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch
from test_model import model_batch

from infer_paper import load_actor, parse_args, predict
from minimal_cad.standalone_inference import (
    build_observation,
    encode_instruction,
    execute_without_target,
    load_cloud,
    sample_cloud,
)


def test_prediction_matches_free_actor_without_mutating_inputs(model_batch):
    model, batched, _ = model_batch
    model.eval().requires_grad_(False)
    features = {key: value[0].clone() for key, value in batched.items()}
    before = {key: value.clone() for key, value in features.items()}
    with torch.inference_mode():
        expected = model.sample_flow(
            model({key: value[:1] for key, value in batched.items()})
        )
    actual = predict(model, features, torch.device("cpu"))
    assert actual == {key: value[0].tolist() for key, value in expected.items()}
    for key in before:
        torch.testing.assert_close(before[key], features[key], rtol=0, atol=0)
    assert all(parameter.grad is None for parameter in model.parameters())


def test_checkpoint_config_conflict_is_rejected(model_batch, tmp_path):
    model, _, _ = model_batch
    config = asdict(model.config)
    payload = {
        "schema": "cad_autonomous.checkpoint.v3",
        "decode_policy": "autonomous_v3_no_semantic_override",
        "model_config": config,
        "spec": {"model_config": dict(config, max_curves=config["max_curves"] + 1)},
        "model": model.state_dict(),
    }
    path = tmp_path / "wrong.pt"
    torch.save(payload, path)
    with pytest.raises(ValueError, match="配置与数据契约"):
        load_actor(path, torch.device("cpu"))


def test_existing_results_cannot_be_overwritten(tmp_path):
    source = tmp_path / "input.file"
    source.write_text("input")
    with pytest.raises(SystemExit):
        parse_args(
            [
                "--current-step",
                str(source),
                "--current-points",
                str(source),
                "--target-points",
                str(source),
                "--checkpoint",
                str(source),
                "--freecad-cmd",
                "/usr/bin/true",
                "--text",
                "create profile",
                "--output-dir",
                str(tmp_path),
            ]
        )
    assert source.read_text() == "input"


@pytest.mark.parametrize("extension", ["npy", "npz", "csv"])
def test_cloud_loader_preserves_physical_points_and_normalizes_normals(
    tmp_path, extension
):
    points = np.array(
        [[100.0, 200.0, 300.0], [102.0, 201.0, 300.0], [99.0, 204.0, 300.0]],
        dtype=np.float32,
    )
    normals = np.array([[0.0, 0.0, 2.0]] * 3, dtype=np.float32)
    path = tmp_path / f"points.{extension}"
    if extension == "npz":
        np.savez(path, points=points, normals=normals)
    elif extension == "npy":
        np.save(path, np.column_stack((points, normals)))
    else:
        np.savetxt(path, np.column_stack((points, normals)), delimiter=",")
    cloud = load_cloud(path)
    np.testing.assert_array_equal(cloud["points"], points)
    np.testing.assert_allclose(cloud["normals"], [[0.0, 0.0, 1.0]] * 3)


def test_missing_normals_are_estimated_without_changing_sampled_positions():
    x, y = np.meshgrid(np.linspace(-2, 2, 9), np.linspace(-2, 2, 9))
    points = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, 5.0))).astype(
        np.float32
    )
    cloud = {"points": points, "normals": None}
    sampled, normals, method = sample_cloud(cloud, 512, np.random.default_rng(7))
    assert sampled.shape == normals.shape == (512, 3)
    assert set(map(tuple, sampled)).issubset(set(map(tuple, points)))
    np.testing.assert_allclose(np.abs(normals[:, 2]), 1.0)
    assert method.startswith("estimated_")


@pytest.mark.parametrize(
    "values",
    [
        np.empty((0, 3)),
        np.ones((3, 2)),
        np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [np.nan, 1.0, 0.0]]),
    ],
)
def test_invalid_clouds_are_rejected_before_model_loading(tmp_path, values):
    path = tmp_path / "invalid.npy"
    np.save(path, values)
    with pytest.raises(ValueError):
        load_cloud(path)


def test_language_uses_saved_vocabulary_and_reports_unknown_words():
    spec = {
        "language_contract": {
            "vocab": ["<pad>", "<unk>", "create", "profile"],
            "max_tokens": 4,
            "tokenizer": "saved_test_contract",
        }
    }
    features, receipt = encode_instruction("create a profile with dimensions", spec)
    assert features["language_token_ids"].tolist() == [2, 1, 3, 1]
    assert receipt["unknown_words"] == ["a", "with", "dimensions"]
    assert receipt["truncated"]
    with pytest.raises(ValueError, match="没有可识别"):
        encode_instruction("画一个圆", spec)


def test_observation_uses_supplied_clouds_and_current_step_entities(monkeypatch):
    import cad_foundation.vla.point_delta as points_module
    import cad_vla_flow.dataset as dataset

    canonical = {"points": np.zeros((3, 3))}
    monkeypatch.setattr(points_module, "load_surface_points", lambda path: canonical)
    entities = [{"entity_type": "construction_plane", "surface_type_id": 31}]

    def aggregate(surface, **kwargs):
        assert surface is canonical
        return np.zeros((2, 16), np.float32), np.array([True, False]), entities

    monkeypatch.setattr(dataset, "aggregate_face_entities", aggregate)
    monkeypatch.setattr(
        dataset,
        "pointercad_brep_tensors",
        lambda *args, **kwargs: tuple(np.zeros((2,), np.float32) for _ in range(6)),
    )

    class Plane:
        def to_dict(self):
            return {"origin_mm": [0, 0, 0]}

    monkeypatch.setattr(dataset, "support_plane_from_entity", lambda entity: Plane())
    target = {
        "points": np.array(
            [[10.0, 20.0, 30.0], [12.0, 20.0, 30.0], [10.0, 22.0, 30.0]], np.float32
        ),
        "normals": np.array([[0.0, 0.0, 1.0]] * 3, np.float32),
    }
    current = {"points": target["points"] + [1, 0, 0], "normals": target["normals"]}
    geometry = {
        "surface": "current_surface.npz",
        "brep": "current_brep.npz",
        "current_step": "actual.step",
    }
    config = {
        "data": {
            "num_points": 512,
            "max_entities": 2,
            "entity_feature_dim": 16,
            "pointercad_max_edges": 2,
        }
    }
    item, metadata = build_observation(current, target, geometry, config, 1)
    recovered = (
        item["current_points"].numpy() * metadata["scale_mm"]
        + metadata["normalization_center"]
    )
    assert all(
        np.any(np.all(np.isclose(current["points"], point, atol=1e-5), axis=1))
        for point in recovered
    )
    assert metadata["current_step"] == "actual.step"
    assert (
        "target_step" not in metadata
        and "goal_step" not in metadata
        and "targets" not in item
    )


def test_execution_does_not_require_or_supply_target_step(tmp_path, monkeypatch):
    import minimal_cad.cad_validation as validation
    import minimal_cad.sketch_executor as sketch

    class Encoded:
        def to_json(self):
            return {"action": "predicted"}

        def to_dict(self):
            return {"profile": "predicted"}

    monkeypatch.setattr(
        validation,
        "compile_prediction",
        lambda *args: (Encoded(), Encoded(), Encoded()),
    )
    monkeypatch.setattr(validation, "verify_binding", lambda *args: None)

    class Executor:
        def __init__(self, **kwargs):
            pass

        def execute(self, compiled, ir, context, **kwargs):
            assert context.current_step == Path("current.step")
            assert context.goal_step is None and context.next_step is None
            assert context.goal_point_path is None

            class Result:
                def to_json(self):
                    return {
                        "executed": True,
                        "solid_valid": True,
                        "total_score": float("-inf"),
                    }

            return Result()

    monkeypatch.setattr(sketch, "SketchFreeCADExecutor", Executor)
    result = execute_without_target(
        {"metadata": {"current_step": "current.step", "entities": []}},
        {},
        {},
        tmp_path,
        "/unused/freecad",
        10,
    )
    assert result["executed"] and result["total_score"] is None
    assert (tmp_path / "action.json").is_file() and (
        tmp_path / "execution.json"
    ).is_file()
