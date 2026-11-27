"""Protect source mixing and state/view identities without loading tensors on GPU."""
from collections import Counter

import pytest
import torch
from test_model import model_batch

from minimal_cad.batched import RowBatches
from minimal_cad.mixture import BalancedRowSampler


def row(trajectory, state, view, iteration=0):
    metadata = dict(sample_id=f"{iteration}/{trajectory}/{state}/{view}",
                    trajectory_id=trajectory, state_id=state, view_id=view)
    if iteration:
        metadata["dagger"] = {"iteration": iteration}
    return dict(features={"x": torch.tensor(view)}, targets={"y": torch.tensor(view)},
                metadata=metadata)


def test_mixture_source_probabilities_and_counts():
    rows = [row("part", f"state-{i}", view, iteration)
            for iteration in (0, 1, 2) for i in range(2) for view in range(5)]
    sampler = BalancedRowSampler(rows, iteration=2, seed=17)
    indices = sampler.next_indices(20000)
    counts = Counter(rows[index]["metadata"].get("dagger", {}).get("iteration", 0)
                     for index in indices)
    assert counts[0] / len(indices) == pytest.approx(.4, abs=.015)
    assert counts[1] / len(indices) == pytest.approx(.2, abs=.015)
    assert counts[2] / len(indices) == pytest.approx(.4, abs=.015)
    receipt = sampler.receipt()
    assert receipt["draws"] == 20000
    assert sum(receipt["actual_source_draw_counts"].values()) == 20000
    assert receipt["available"]["canonical"] == dict(rows=10, trajectories=1, unique_states=2, views=10)


def test_no_history_uses_60_40_and_missing_current_is_rejected():
    rows = [row("part", "gt", 0), row("part", "executed", 0, 1)]
    sampler = BalancedRowSampler(rows, iteration=1)
    assert sampler.receipt()["requested_source_probabilities"] == {"canonical": .6, "current": .4}
    assert sampler.receipt()["history_absent_reallocation"]
    with pytest.raises(ValueError, match="no current-round"):
        BalancedRowSampler(rows[:1], iteration=1)
    with pytest.raises(ValueError, match="canonical"):
        BalancedRowSampler(rows[1:], iteration=1)
    with pytest.raises(ValueError, match="outside current round"):
        BalancedRowSampler([row("part", "gt", 0), row("part", "future", 0, 2)], iteration=1)


def test_trajectory_then_state_then_view_prevents_multiplicity_bias():
    # Part A has five times as many states as B; A0 has five times as many
    # views as A1. None of these multiplicities may change its parent's mass.
    rows = [row("A", f"A{i}", view) for i in range(5)
            for view in range(5 if i == 0 else 1)] + [row("B", "B0", 0)]
    sampler = BalancedRowSampler(rows, seed=932)
    indices = sampler.next_indices(30000)
    counts = Counter((rows[index]["metadata"]["trajectory_id"], rows[index]["metadata"]["state_id"])
                     for index in indices)
    total_a = sum(count for (trajectory, _), count in counts.items() if trajectory == "A")
    assert total_a / len(indices) == pytest.approx(.5, abs=.015)
    for i in range(5):
        assert counts[("A", f"A{i}")] / total_a == pytest.approx(.2, abs=.02)
    views = Counter(rows[index]["metadata"]["view_id"] for index in indices
                    if rows[index]["metadata"]["state_id"] == "A0")
    for count in views.values():
        assert count / counts[("A", "A0")] == pytest.approx(.2, abs=.025)


def test_executed_states_are_distinct_even_for_same_transition():
    rows = [row("part", state, view, 1) for state in ("geom-a", "geom-b") for view in range(5)]
    for value in rows:
        value["metadata"]["source_sample_id"] = "same-canonical-transition"
    sampler = BalancedRowSampler(rows)
    assert sampler.receipt()["available"]["all"]["unique_states"] == 2


@pytest.mark.parametrize("with_protocol", [False, True])
def test_identical_historical_geometry_keeps_views_from_different_rounds(with_protocol):
    rows = [row("part", "gt", 0),
            row("part", "same-executed-geometry", 0, 1),
            row("part", "same-executed-geometry", 0, 2),
            row("part", "current-geometry", 0, 3)]
    if with_protocol:
        for value in rows[1:]:
            metadata = value["metadata"]
            metadata["multiview_sampling"] = dict(stage="dagger", view_id=0,
                                                   round_id=metadata["dagger"]["iteration"], seed=20261015)
    sampler = BalancedRowSampler(rows, iteration=3)
    assert sampler.receipt()["available"]["history"] == dict(
        rows=2, trajectories=1, unique_states=1, views=2)
    sampled = set(sampler.next_indices(500))
    assert 1 in sampled and 2 in sampled
    with pytest.raises(ValueError, match="duplicate observation view"):
        BalancedRowSampler(rows + [rows[1]], iteration=3)


def test_balanced_batches_reproducible_and_full_traversal_preserves_rng():
    rows = [row("part", "s", view) for view in range(5)]
    first = BalancedRowSampler(rows, seed=123)
    second = BalancedRowSampler(rows, seed=123)
    batches = RowBatches(rows, "cpu", 2, sampler=first)
    observed = [value for batch in batches.for_each() for value in batch["features"]["x"].tolist()]
    assert observed == list(range(5))
    assert first.draws == 0
    assert first.next_indices(20) == second.next_indices(20)
    assert len(batches.next()["metadata"]) == 2
    assert batches.sampling_receipt()["draws"] == 22


def test_duplicate_or_ambiguous_views_are_rejected():
    value = row("part", "state", 0)
    with pytest.raises(ValueError, match="duplicate observation view"):
        BalancedRowSampler([value, value])
    del value["metadata"]["trajectory_id"]
    with pytest.raises(ValueError, match="trajectory_id"):
        BalancedRowSampler([value])


def test_pre_adaptation_covers_every_view_even_for_a_long_trajectory_then_rebalances():
    # A long part cannot hide one of its views behind uniform-trajectory draws.
    rows = [row("long", f"state-{state}", view) for state in range(43) for view in range(5)]
    rows += [row("short", "state", view) for view in range(5)]
    sampler = BalancedRowSampler(rows, seed=932, full_coverage_first=True)
    with pytest.raises(RuntimeError, match="begin_stage"):
        sampler.next_indices(16)
    sampler.begin_stage("discrete", draw_budget=16000)
    observed = []
    while len(observed) < len(rows):
        observed.extend(sampler.next_indices(min(16, len(rows) - len(observed))))
    assert len(set(observed)) == len(rows)
    assert sampler.stage_coverage_complete
    assert sampler.receipt()["stage_coverage"]["discrete"]["unique_observations"] == len(rows)
    balanced = sampler.next_indices(10000)
    short_count = sum(rows[index]["metadata"]["trajectory_id"] == "short" for index in balanced)
    assert short_count / len(balanced) == pytest.approx(.5, abs=.02)


def test_pre_adaptation_resets_coverage_for_each_stage():
    rows = [row("part", "state", view) for view in range(5)]
    sampler = BalancedRowSampler(rows, seed=23, full_coverage_first=True)
    sampler.begin_stage("discrete", draw_budget=8)
    assert set(sampler.next_indices(5)) == set(range(5))
    assert sampler.stage_coverage_complete
    sampler.begin_stage("flow", draw_budget=8)
    assert not sampler.stage_coverage_complete
    assert set(sampler.next_indices(5)) == set(range(5))
    receipt = sampler.receipt()
    for stage in ("discrete", "flow"):
        assert receipt["stage_coverage"][stage]["coverage_complete"]
        assert receipt["stage_coverage"][stage]["unique_observations"] == 5


def test_pre_adaptation_rejects_insufficient_budget_and_dagger_coverage_override():
    rows = [row("part", "state", view) for view in range(5)]
    sampler = BalancedRowSampler(rows, full_coverage_first=True)
    with pytest.raises(ValueError, match="insufficient observation coverage budget"):
        sampler.begin_stage("discrete", draw_budget=4)
    with pytest.raises(ValueError, match="iteration-zero"):
        BalancedRowSampler(rows, iteration=1, full_coverage_first=True)


def test_sampler_works_with_lazy_shards(tmp_path):
    from test_sharded_cache import _index
    from minimal_cad.data import load_cache
    # Inject sampler identities into the small shards, then rebuild their
    # content hashes so the ordinary ShardedRows validation remains enabled.
    import hashlib
    import json
    index_path = _index(tmp_path)
    payload = json.loads(index_path.read_text())
    for descriptor in payload["splits"]["train"]["shards"]:
        path = tmp_path / descriptor["path"]
        data = torch.load(path, weights_only=False)
        for value in data["rows"]:
            sample_id = value["metadata"]["sample_id"]
            value["metadata"].update(trajectory_id="part", state_id=sample_id, view_id=0)
        torch.save(data, path)
        descriptor["size_bytes"] = path.stat().st_size
        descriptor["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    index_path.write_text(json.dumps(payload))
    rows = load_cache(index_path, train_limit=5, val_limit=1)["train"]
    sampler = BalancedRowSampler(rows)
    assert len(rows._cache) == 1
    batch = RowBatches(rows, "cpu", 2, sampler=sampler).next()
    assert len(batch["metadata"]) == 2
    assert sampler.receipt()["available"]["all"]["unique_states"] == 5


@pytest.mark.parametrize("mode", ["views", "mixture", "insufficient", "views_early_stop"])
def test_two_stage_cli_smoke_reports_sampling_and_preserves_freeze(
        tmp_path, monkeypatch, model_batch, mode):
    """Exercise the actual trainer, evaluation and receipts on bounded CPU rows."""
    from dataclasses import asdict
    import json
    import sys
    from minimal_cad.data import CAPACITY, CAPACITY_SCHEMA, SCHEMA
    from tools import train

    model, features, targets = model_batch
    rows = []
    count = 5 if mode == "views_early_stop" else 2
    for index in range(count):
        metadata = dict(sample_id=f"sample-{index}", trajectory_id="part",
                        state_id=f"state-{index}", view_id=0)
        if mode == "mixture" and index == 1:
            metadata["dagger"] = {"iteration": 1}
        rows.append(dict(features={key: value[index % 2] for key, value in features.items()},
                         targets={key: value[index % 2] for key, value in targets.items()},
                         metadata=metadata))
    cache_path = tmp_path / "cache.pt"
    spec = dict(capacity=CAPACITY, capacity_schema=CAPACITY_SCHEMA,
                model_config=asdict(model.config), profile_contract=model.quantizers.profile.to_dict(),
                distance_contract=model.quantizers.distance.to_dict(),
                operations=["UNKNOWN", "NewBodyFeatureOperation", "JoinFeatureOperation",
                            "CutFeatureOperation", "IntersectFeatureOperation"],
                extent_types=["UNKNOWN", "OneSideFeatureExtentType", "SymmetricFeatureExtentType",
                              "TwoSidesFeatureExtentType"])
    torch.save(dict(schema=SCHEMA, train=rows, val=rows[:2], spec=spec), cache_path)
    run = tmp_path / "run"
    arguments = ["train.py", "--cache", str(cache_path), "--run-dir", str(run), "--device", "cpu",
                 "--stage1-steps", "2", "--stage2-steps", "2", "--stage2-policy", "budget",
                 "--batch-size", "2", "--hidden-dim", "24", "--heads", "6", "--eval-every", "1",
                 "--train-limit", str(count), "--val-limit", "2", "--grad-clip", "1"]
    arguments += ["--dagger-mixture-iteration", "1"] if mode == "mixture" else ["--balanced-views"]
    if mode == "insufficient":
        arguments[arguments.index("--stage1-steps") + 1] = "1"
        arguments[arguments.index("--batch-size") + 1] = "1"
    if mode == "views_early_stop":
        arguments[arguments.index("--stage1-steps") + 1] = "4"
        arguments[arguments.index("--stage2-steps") + 1] = "4"
        monkeypatch.setattr(train, "discrete_gate", lambda *_: True)
        monkeypatch.setattr(train, "flow_gate", lambda *_: True)
    monkeypatch.setattr(sys, "argv", arguments)
    if mode == "insufficient":
        with pytest.raises(ValueError, match="insufficient observation coverage budget"):
            train.main()
        assert json.loads((run / "status.json").read_text())["status"] == "FAILED"
        assert not (run / "final.pt").exists()
        return
    train.main()
    receipt = json.loads((run / "sampling_receipt.json").read_text())
    expected_draws = 12 if mode == "views_early_stop" else 8
    assert receipt["draws"] == expected_draws
    assert sum(receipt["actual_source_draw_counts"].values()) == expected_draws
    final = json.loads((run / "final_metrics.json").read_text())
    assert final["training_sampling"] == receipt
    assert len(final["train"]["predictions"]) == count
    if mode == "views_early_stop":
        assert final["update_counts"] == {"discrete": 3, "flow": 3}
    for stage in ("discrete", "flow"):
        coverage = receipt["stage_coverage"][stage]
        if mode.startswith("views"):
            assert coverage["unique_observations"] == count
            assert coverage["coverage_complete"]
        assert coverage["required"] == mode.startswith("views")
        freeze = json.loads((run / f"{stage}_freeze_receipt.json").read_text())
        assert freeze["unchanged"] and freeze["frozen_gradients_absent_all_steps"]
        assert any(freeze["trainable_tensor_changed"].values())
