"""Guard the minimal actor's supervision, inference, and bounded-flow boundary."""
import copy

import pytest
import torch
import torch.nn.functional as F

from minimal_cad.model import MinimalCADModel, ModelConfig
from minimal_cad.metrics import discrete_metrics
from minimal_cad.quantizer import ordered_classification_loss, topology_masks


@pytest.fixture
def model_batch():
    torch.manual_seed(9)
    torch.set_num_threads(2)
    profile = {"schema": "cad_vla_flow.profile_geometry_fsq.v1",
               "slot_kinds": ["signed"] * 4 + ["positive"], "bin_count": 64,
               "max_normalized_magnitude": 4., "latent_contraction": .999755859375}
    distance = {"schema": "cad_vla_flow.ordered_magnitude_fsq.v1", "bin_count": 64,
                "max_magnitude_ratio": 32., "latent_contraction": .999755859375}
    model = MinimalCADModel(ModelConfig(memory_dim=24, hidden_dim=24, num_heads=6,
                                       max_curves=3), profile, distance)
    features = {
        "memory": torch.randn(2, 9, 24), "memory_mask": torch.tensor([[True] * 7 + [False] * 2] * 2),
        "entities": torch.randn(2, 3, 24), "entity_mask": torch.tensor([[True, True, False]] * 2),
        "pointer_mask": torch.tensor([[True, True, False]] * 2),
        "operation_mask": torch.tensor([[False, True, True, False, False]] * 2),
        "extent_mask": torch.tensor([[False, True, False, False]] * 2),
        "direction_mask": torch.tensor([[False, True, True, False]] * 2),
        "scale": torch.tensor([10., 20.]),
    }
    targets = {
        "operation": torch.tensor([1, 2]), "pointer": torch.tensor([0, 1]),
        "extent": torch.tensor([1, 1]), "direction": torch.tensor([1, 2]),
        "profile_count": torch.ones(2, dtype=torch.long),
        "loop_count": torch.ones(2, 1, dtype=torch.long),
        "curve_count": torch.tensor([[[1]], [[3]]]),
        "loop_is_outer": torch.ones(2, 1, 1, dtype=torch.bool),
        "curve_type": torch.tensor([[[[2, 0, 0]]], [[[1, 1, 1]]]]),
        "curve_normal_sign": torch.ones(2, 1, 1, 3, dtype=torch.long),
    }
    active = topology_masks(targets)["geometry"]
    values = torch.zeros(2, 1, 1, 3, 5)
    values[0, 0, 0, 0, 2:] = torch.tensor([.1, -.2, .3])
    values[1, 0, 0, :, :2] = torch.tensor([[-.2, .2], [.2, .2], [0., -.2]])
    encoded = model.quantizers.profile.encode_torch(values, model.quantizers.profile.slot_kinds, active)
    distances = [model.quantizers.distance.encode_magnitude(v, scale_mm=s)
                 for v, s in ((2., 10.), (15., 20.))]
    targets.update(profile_codes=encoded.codes, profile_values=values, profile_active_mask=active,
                   profile_residual_latent=encoded.residual_latent,
                   distance_code=torch.tensor([v.code for v in distances]),
                   distance_residual_latent=torch.tensor([v.atanh_latent for v in distances]),
                   distance_mm=torch.tensor([2., -15.]))
    return model, features, targets


def test_padding_invariance_without_prior(model_batch):
    model, features, _ = model_batch
    original = model(features)
    changed = copy.deepcopy(features)
    changed["memory"][~changed["memory_mask"]] = 1e7
    changed["entities"][~changed["entity_mask"]] = -1e7
    perturbed = model(changed)
    for name in original["logits"]:
        torch.testing.assert_close(original["logits"][name], perturbed["logits"][name], rtol=0, atol=0)
    assert original["pred"]["pointer"].ne(2).all()


@pytest.mark.parametrize("field", ["base_operation_logits", "base_pointer_logits"])
def test_frozen_decision_priors_are_rejected(model_batch, field):
    model, features, _ = model_batch
    features = dict(features, **{field: 0})
    with pytest.raises(ValueError, match="forbids frozen-logit priors"):
        model(features)


@pytest.mark.parametrize("version", [1, 2])
def test_old_actor_architecture_is_rejected(model_batch, version):
    model, _, _ = model_batch
    with pytest.raises(ValueError, match="v1/v2 weights are incompatible"):
        MinimalCADModel(ModelConfig(architecture_version=version),
                        model.quantizers.profile.to_dict(), model.quantizers.distance.to_dict())


def test_semantic_action_masks_do_not_change_logits_or_gradients(model_batch):
    model, features, targets = model_batch
    baseline = model(features, teacher=targets)
    changed = copy.deepcopy(features)
    for name in ("operation_mask", "extent_mask", "direction_mask"):
        changed[name] = ~changed[name]
    intervention = model(changed, teacher=targets)
    absent = model({name: value for name, value in features.items()
                    if name not in {"operation_mask", "extent_mask", "direction_mask"}}, teacher=targets)
    for name in baseline["logits"]:
        torch.testing.assert_close(baseline["logits"][name], intervention["logits"][name], rtol=0, atol=0)
        torch.testing.assert_close(baseline["logits"][name], absent["logits"][name], rtol=0, atol=0)
    loss = model.discrete_loss(baseline, targets)[0]
    altered_loss = model.discrete_loss(intervention, targets)[0]
    parameters = (model.operation_head.weight, model.extent_head.weight, model.direction_head.weight)
    gradients = torch.autograd.grad(loss, parameters)
    altered_gradients = torch.autograd.grad(altered_loss, parameters)
    for before, after in zip(gradients, altered_gradients):
        assert before.abs().sum() > 0
        torch.testing.assert_close(before, after, rtol=0, atol=0)


@pytest.mark.parametrize("operation", [1, 2, 3, 4])
@pytest.mark.parametrize("extent", [1, 2, 3])
@pytest.mark.parametrize("direction", [1, 2, 3])
def test_all_known_action_categories_can_be_predicted(model_batch, operation, extent, direction):
    model, features, _ = model_batch
    with torch.no_grad():
        for head, choice in ((model.operation_head, operation), (model.extent_head, extent),
                             (model.direction_head, direction)):
            head.weight.zero_()
            head.bias.zero_()
            head.bias[0] = 200
            head.bias[choice] = 100
        output = model(features)
    for field, choice in (("operation", operation), ("extent", extent), ("direction", direction)):
        assert output["pred"][field].eq(choice).all()
        assert output["raw_logits"][field].argmax(-1).eq(0).all()
    assert not output["context"]["teacher_parent_used"]


def test_free_masks_follow_predictions_and_gt_codes_never_enter_actor(model_batch):
    model, features, targets = model_batch
    free = model(features)
    torch.testing.assert_close(free["pred"]["profile_active_mask"], topology_masks(free["pred"])["geometry"])
    teacher = model(features, teacher=targets)
    changed = copy.deepcopy(targets)
    changed["profile_codes"] = 63 - targets["profile_codes"]
    changed["distance_code"] = 63 - targets["distance_code"]
    changed["profile_active_mask"] = ~targets["profile_active_mask"]
    changed_output = model(features, teacher=changed)
    for name in teacher["logits"]:
        torch.testing.assert_close(teacher["logits"][name], changed_output["logits"][name], rtol=0, atol=0)
    torch.testing.assert_close(teacher["pred"]["profile_active_mask"], targets["profile_active_mask"])


def test_two_stage_gradients_are_disjoint(model_batch):
    model, features, targets = model_batch
    loss, _ = model.discrete_loss(model(features, teacher=targets), targets)
    loss.backward()
    assert torch.isfinite(loss)
    assert any(p.grad is not None for name, p in model.named_parameters() if "flow." not in name)
    assert all(p.grad is None for name, p in model.named_parameters() if "flow." in name)
    model.zero_grad(set_to_none=True)
    model.set_stage("flow")
    out = model(features, teacher=targets)
    loss, _ = model.flow_loss(out, targets)
    loss.backward()
    assert torch.isfinite(loss)
    assert any(p.grad is not None for name, p in model.named_parameters() if "flow." in name)
    assert all(p.grad is None for name, p in model.named_parameters() if "flow." not in name)
    with pytest.raises(ValueError, match="explicit teacher"):
        model.flow_loss(model(features), targets)


@pytest.mark.parametrize("sign", [-1, 1])
def test_extreme_velocity_stays_in_canonical_bin(model_batch, sign):
    model, features, targets = model_batch
    model.set_stage("flow")
    with torch.no_grad():
        model.profile_flow.velocity_net[-1].bias.fill_(sign * 1e6)
        model.distance_flow.velocity_net[-1].bias.fill_(sign * 1e6)
        prediction = model.sample_flow(model(features, teacher=targets), codes_from=targets)
    assert torch.isfinite(prediction["profile_values"]).all()
    assert torch.isfinite(prediction["distance_mm"]).all()
    assert (prediction["profile_residual_latent"].abs() < model.quantizers.profile.maximum_latent).all()
    assert (prediction["distance_residual_latent"].abs() < model.quantizers.distance.maximum_latent).all()
    assert prediction["profile_residual_latent"][~targets["profile_active_mask"]].eq(0).all()
    # Re-encoding decoded physical values must remain in the predicted bin.
    reencoded = model.quantizers.profile.encode_torch(
        prediction["profile_values"], model.quantizers.profile.slot_kinds, targets["profile_active_mask"]
    )
    torch.testing.assert_close(reencoded.codes[targets["profile_active_mask"]], targets["profile_codes"][targets["profile_active_mask"]])


def test_fsq_class_weight_changes_loss_and_rare_bin_gradient():
    codes = torch.tensor([0, 1])
    logits = torch.tensor([[3., 0.], [2., 0.]], requires_grad=True)
    args = (codes, torch.tensor([0., 1.]), torch.tensor([0., 1.]), torch.ones(2, dtype=torch.bool), 1.)
    unweighted = ordered_classification_loss(logits, *args)[0]
    weighted = ordered_classification_loss(logits, *args, class_weight=[1., 9.])[0]
    torch.testing.assert_close(weighted, F.cross_entropy(logits, codes, weight=torch.tensor([1., 9.])))
    plain_gradient = torch.autograd.grad(unweighted, logits, retain_graph=True)[0]
    weighted_gradient = torch.autograd.grad(weighted, logits)[0]
    assert weighted > unweighted
    assert weighted_gradient[1].abs().sum() > plain_gradient[1].abs().sum()


def test_fsq_weights_are_used_by_both_model_heads(model_batch):
    model, features, targets = model_batch
    output = model(features, teacher=targets)
    _, plain = model.discrete_loss(output, targets)
    weights = torch.ones(64)
    weights[targets["profile_codes"][0, 0, 0, 0, 2]] = 9
    weights[targets["distance_code"][1]] = 11
    _, weighted = model.discrete_loss(output, targets, {"profile_codes": weights, "distance_code": weights})
    assert not torch.isclose(plain["profile_fsq_ce"], weighted["profile_fsq_ce"])
    assert not torch.isclose(plain["distance_fsq_ce"], weighted["distance_fsq_ce"])


@pytest.fixture
def hierarchical_batch(model_batch):
    old_model, features, original = model_batch
    model = MinimalCADModel(
        ModelConfig(memory_dim=24, hidden_dim=24, num_heads=6,
                    max_profiles=2, max_loops=3, max_curves=16),
        old_model.quantizers.profile.to_dict(), old_model.quantizers.distance.to_dict(),
    )
    targets = copy.deepcopy(original)
    targets.update(
        profile_count=torch.tensor([1, 2]),
        loop_count=torch.tensor([[3, 0], [1, 1]]),
        curve_count=torch.tensor([[[1, 4, 2], [0, 0, 0]], [[12, 0, 0], [1, 0, 0]]]),
        loop_is_outer=torch.tensor([[[1, 0, 0], [0, 0, 0]], [[1, 0, 0], [1, 0, 0]]]),
        curve_type=torch.zeros(2, 2, 3, 16, dtype=torch.long),
        curve_normal_sign=torch.ones(2, 2, 3, 16, dtype=torch.long),
    )
    targets["curve_type"][0, 0, 0, 0] = 2
    targets["curve_type"][0, 0, 1, :4] = torch.tensor([1, 3, 1, 3])
    targets["curve_type"][0, 0, 2, :2] = torch.tensor([1, 3])
    targets["curve_type"][1, 0, 0, :12] = 1
    targets["curve_type"][1, 1, 0, 0] = 2
    active = topology_masks(targets)["geometry"]
    values = torch.randn(2, 2, 3, 16, 5) * .2
    values[..., 4] = values[..., 4].abs() + .1
    values *= active
    encoded = model.quantizers.profile.encode_torch(values, model.quantizers.profile.slot_kinds, active)
    targets.update(profile_values=values, profile_active_mask=active,
                   profile_codes=encoded.codes, profile_residual_latent=encoded.residual_latent)
    return model, features, targets


def test_gt_parent_arc_sign_diagnostic_does_not_reuse_wrong_type_prediction(hierarchical_batch):
    model, features, targets = hierarchical_batch
    targets = copy.deepcopy(targets)
    targets["curve_normal_sign"] = torch.where(targets["curve_type"].ge(2), -1, 1)
    with torch.no_grad():
        model.curve_type_head.weight.zero_()
        model.curve_type_head.bias.copy_(torch.tensor([0., 10., 0., -10.]))
        model.normal_sign_head.weight.zero_()
        model.normal_sign_head.bias.copy_(torch.tensor([0., 10.]))
        for head, count in ((model.profile_count_head, 1), (model.loop_count_head, 1),
                            (model.curve_count_head, 4)):
            head.weight.zero_()
            head.bias.zero_()
            head.bias[count] = 100
        conditional = model(features, teacher=targets)
        free = model(features)

    arc_slot = (0, 0, 1, 1)
    assert targets["curve_type"][arc_slot] == 3
    assert conditional["pred"]["curve_type"][arc_slot] == 1
    assert conditional["pred"]["curve_normal_sign"][arc_slot] == -1
    report = discrete_metrics(conditional, targets)
    assert report["curve_normal_sign_exact"] == 1
    assert report["curve_type_exact"] < 1
    # Without teacher parents, predicted Lines still have canonical +1 signs.
    free_active = topology_masks(free["pred"])["curve"]
    assert free["pred"]["curve_type"][free_active].eq(1).all()
    assert free["pred"]["curve_normal_sign"].eq(1).all()


def test_correct_free_action_and_teacher_with_ignored_signs_have_identical_flow(hierarchical_batch):
    model, features, _ = hierarchical_batch
    with torch.no_grad():
        for head, count in ((model.profile_count_head, 1), (model.loop_count_head, 2),
                            (model.curve_count_head, 4)):
            head.weight.zero_()
            head.bias.zero_()
            head.bias[count] = 100
        model.curve_type_head.weight.zero_()
        model.curve_type_head.bias.copy_(torch.tensor([0., 10., 0., -10.]))
        # A nonzero velocity is essential: the zero-initialized Flow otherwise
        # returns equal bin centers even when its conditioning differs.
        model.profile_flow.velocity_net[-1].weight.normal_(std=0.02)
        free = model(features)
        target = {name: value.clone() for name, value in free["pred"].items()}
        masks = topology_masks(target)
        ignored_signs = ~(masks["curve"] & target["curve_type"].ge(2))
        assert (masks["curve"] & target["curve_type"].eq(1)).any()
        assert (~masks["curve"]).any()
        target["curve_normal_sign"][ignored_signs] = -1
        assert discrete_metrics(free, target)["complete_discrete_exact"] == 1
        teacher = model(features, teacher=target)
        free_flow = model.sample_flow(free)
        teacher_flow = model.sample_flow(teacher, codes_from=target)

    torch.testing.assert_close(free["context"]["curve"], teacher["context"]["curve"], rtol=0, atol=0)
    torch.testing.assert_close(free["logits"]["profile_codes"], teacher["logits"]["profile_codes"], rtol=0, atol=0)
    assert free_flow["profile_residual_latent"][masks["geometry"]].abs().max() > 0
    torch.testing.assert_close(free_flow["profile_values"], teacher_flow["profile_values"], rtol=0, atol=0)
    torch.testing.assert_close(free_flow["distance_mm"], teacher_flow["distance_mm"], rtol=0, atol=0)


@pytest.mark.parametrize("parent_field,child_field", [
    ("operation", "pointer"), ("pointer", "extent"),
    ("extent", "direction"), ("direction", "distance_code"),
    ("profile_count", "loop_count"), ("loop_count", "curve_count"),
    ("loop_is_outer", "curve_count"), ("curve_count", "curve_type"),
    ("curve_type", "curve_normal_sign"), ("curve_normal_sign", "profile_codes"),
])
def test_teacher_parents_causally_condition_descendants(hierarchical_batch, parent_field, child_field):
    model, features, targets = hierarchical_batch
    with torch.no_grad():
        # Make the trainable operation-to-pointer dependency deterministic.
        model.pointer_query.weight.copy_(torch.eye(24) * .1)
    baseline = model(features, teacher=targets)
    changed = copy.deepcopy(targets)
    if parent_field in {"operation", "extent", "direction"}:
        changed[parent_field][0] = 2 if int(changed[parent_field][0]) == 1 else 1
    elif parent_field == "pointer":
        changed[parent_field][0] = 1
    elif parent_field == "profile_count":
        changed[parent_field][0] = 2
    elif parent_field == "loop_count":
        changed[parent_field][0, 0] = 2
    elif parent_field == "loop_is_outer":
        changed[parent_field][0, 0, 1] = 1
    elif parent_field == "curve_count":
        changed[parent_field][0, 0, 1] = 3
    elif parent_field == "curve_type":
        changed[parent_field][0, 0, 1, 0] = 3
    else:
        changed[parent_field][0, 0, 1, 1] = -1
    intervention = model(features, teacher=changed)
    torch.testing.assert_close(baseline["logits"]["operation"], intervention["logits"]["operation"])
    assert not torch.allclose(baseline["logits"][child_field], intervention["logits"][child_field])
    if parent_field in {"profile_count", "loop_count", "loop_is_outer", "curve_count", "curve_type", "curve_normal_sign"}:
        for upstream in ("pointer", "extent", "direction", "distance_code"):
            torch.testing.assert_close(baseline["logits"][upstream], intervention["logits"][upstream])


@pytest.mark.parametrize("profiles,loops,curves", [(1, 1, 1), (2, 3, 2), (2, 1, 12)])
@pytest.mark.parametrize("curve_type", [1, 2, 3])
@pytest.mark.parametrize("loop_role", [0, 1])
def test_free_decoder_learns_roles_types_and_preserves_padding(
        hierarchical_batch, profiles, loops, curves, curve_type, loop_role):
    model, features, _ = hierarchical_batch
    with torch.no_grad():
        for head, count in ((model.profile_count_head, profiles), (model.loop_count_head, loops),
                            (model.curve_count_head, curves)):
            head.weight.zero_()
            head.bias.zero_()
            head.bias[0] = 200  # Empty active branches must remain illegal.
            head.bias[count] = 100
        model.curve_type_head.weight.zero_()
        model.curve_type_head.bias.zero_()
        model.curve_type_head.bias[0] = 300
        model.curve_type_head.bias[curve_type] = 100
        model.loop_role_head.weight.zero_()
        model.loop_role_head.bias.zero_()
        model.loop_role_head.bias[loop_role] = 100
    output = model(features)
    pred = output["pred"]
    masks = topology_masks(pred)
    assert pred["profile_count"].eq(profiles).all()
    assert pred["loop_count"][masks["profile"]].eq(loops).all()
    assert pred["curve_count"][masks["loop"]].eq(curves).all()
    assert pred["loop_count"][~masks["profile"]].eq(0).all()
    assert pred["curve_count"][~masks["loop"]].eq(0).all()
    assert pred["curve_type"][~masks["curve"]].eq(0).all()
    assert pred["loop_is_outer"][masks["loop"]].eq(loop_role).all()
    assert pred["loop_is_outer"][~masks["loop"]].eq(0).all()
    torch.testing.assert_close(pred["profile_active_mask"], masks["geometry"])
    assert pred["profile_codes"][~masks["geometry"]].eq(0).all()
    assert not output["context"]["teacher_parent_used"]
    assert not output["grammar_constrained"]
    assert output["deterministic_fields"] == []
    assert output["decode_policy"] == "autonomous_v3_no_semantic_override"
    # In particular: one Line stays a Line, two Lines stay two Lines, and a
    # multi-curve Circle is not replaced. Executor rejection is a separate step.
    assert pred["curve_type"][masks["curve"]].eq(curve_type).all()
    assert not output["context"]["curve_type_grammar_repair_mask"].any()
    assert output["raw_logits"]["curve_type"].argmax(-1).eq(0).all()


def test_operation_specific_support_masks_remain_in_force(model_batch):
    model, features, targets = model_batch
    features = copy.deepcopy(features)
    masks = features["pointer_mask"][:, None].expand(-1, 5, -1).clone()
    masks[:, 1] = torch.tensor([True, False, False])
    masks[:, 2] = torch.tensor([False, True, False])
    features["pointer_mask"] = masks
    output = model(features, teacher={"operation": targets["operation"]})
    assert output["pred"]["pointer"].tolist() == [0, 1]
    changed = copy.deepcopy(targets)
    changed["operation"] = torch.tensor([2, 1])
    del changed["pointer"]
    intervention = model(features, teacher=changed)
    assert intervention["pred"]["pointer"].tolist() == [1, 0]


def test_loop_roles_and_extent_are_trained_not_deterministic(hierarchical_batch):
    model, features, targets = hierarchical_batch
    before = {"loop_role": model.loop_role_head.weight.detach().clone(),
              "extent": model.extent_head.weight.detach().clone()}
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=.01)
    output = model(features, teacher=targets)
    loss, metrics = model.discrete_loss(output, targets)
    loss.backward()
    assert metrics["loss_loop_is_outer"] > 0
    assert metrics["loss_extent"] > 0
    for head in (model.loop_role_head, model.extent_head):
        assert torch.isfinite(head.weight.grad).all()
        assert head.weight.grad.abs().sum() > 0
    optimizer.step()
    assert not torch.equal(before["loop_role"], model.loop_role_head.weight)
    assert not torch.equal(before["extent"], model.extent_head.weight)


def test_hierarchy_reads_late_c_memory_and_has_trainable_stage_boundaries(hierarchical_batch):
    model, features, targets = hierarchical_batch
    output = model(features, teacher=targets)
    altered = copy.deepcopy(features)
    altered["memory"][:, 6] = torch.randn_like(altered["memory"][:, 6]) * 2
    changed = model(altered, teacher=targets)
    assert not torch.allclose(output["logits"]["profile_codes"], changed["logits"]["profile_codes"])
    loss, _ = model.discrete_loss(output, targets)
    loss.backward()
    assert torch.isfinite(loss)
    for name in ("profile", "loop", "curve"):
        assert model.parent_projections[name][0].weight.grad.abs().sum() > 0
        assert model.hierarchy_blocks[name][0].cross.in_proj_weight.grad.abs().sum() > 0
    assert all(p.grad is None for name, p in model.named_parameters() if "flow." in name)
    model.zero_grad(set_to_none=True)
    model.set_stage("flow")
    output = model(features, teacher=targets)
    flow_loss, _ = model.flow_loss(output, targets)
    flow_loss.backward()
    assert torch.isfinite(flow_loss)
    assert all(p.grad is None for name, p in model.named_parameters() if "flow." not in name)
    pred = model.sample_flow(output, codes_from=targets)
    encoded = model.quantizers.profile.encode_torch(pred["profile_values"], model.quantizers.profile.slot_kinds,
                                                    targets["profile_active_mask"])
    torch.testing.assert_close(encoded.codes, targets["profile_codes"])
