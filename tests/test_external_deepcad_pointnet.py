import ast
from dataclasses import asdict
from pathlib import Path

import pytest
import torch
from torch import nn

from external_baselines.deepcad import DeepCADConfig, DeepCADContinuation
from external_baselines.deepcad.pointnet import GlobalSetAbstraction, OfficialPC2CADEncoder
from external_baselines.runtime import CHECKPOINT_SCHEMA, load_checkpoint, model_config
from external_baselines.transcad.pointnet import PointNetPlusPlus


def _official_pointnet():
    """Read the checked-in source without importing its optional CUDA ops."""
    source = Path(__file__).resolve().parents[1] / "third_party/DeepCAD/pc2cad.py"
    tree = ast.parse(source.read_text())
    definition = next(node for node in tree.body
                      if isinstance(node, ast.ClassDef) and node.name == "PointNet2")

    class RecordedSA(nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            self.spec = kwargs

    namespace = {"nn": nn, "torch": torch, "PointnetSAModule": RecordedSA}
    exec(compile(ast.Module(body=[definition], type_ignores=[]), str(source), "exec"), namespace)
    return namespace["PointNet2"]()


def _tiny(variant="official_pc2cad"):
    torch.set_num_threads(2)
    return DeepCADContinuation(DeepCADConfig(width=32, latent_width=32,
        encoder_layers=1, decoder_layers=1, heads=4, feedforward=64,
        dropout=0, max_length=8, point_encoder_variant=variant))


def _convolutions(module):
    return [(layer.in_channels, layer.out_channels)
            for layer in module.modules() if isinstance(layer, nn.Conv2d)]


def test_default_point_encoder_matches_checked_in_official_architecture():
    reference = _official_pointnet()
    encoder = OfficialPC2CADEncoder()
    assert DeepCADConfig().point_encoder_variant == "official_pc2cad"
    assert len(encoder.stages) + 1 == len(reference.SA_modules) == 4
    for index, (actual, upstream) in enumerate(zip(encoder.stages, reference.SA_modules)):
        spec = upstream.spec
        assert (actual.npoint, actual.radius, actual.nsample) == (
            spec["npoint"], spec["radius"], spec["nsample"])
        widths = list(spec["mlp"])
        widths[0] += 3  # Upstream use_xyz concatenates grouped xyz.
        if index == 0:
            widths[0] += 3  # Declared six-channel normal-input adaptation.
        assert _convolutions(actual) == list(zip(widths[:-1], widths[1:]))
    global_spec = reference.SA_modules[-1].spec
    assert global_spec.get("npoint") is None
    assert global_spec.get("radius") is None
    widths = list(global_spec["mlp"])
    widths[0] += 3
    assert _convolutions(encoder.global_stage) == list(zip(widths[:-1], widths[1:]))
    assert sum(isinstance(layer, nn.BatchNorm2d) for layer in encoder.modules()) == 12
    assert all(layer.bias is None for layer in encoder.modules() if isinstance(layer, nn.Conv2d))
    for actual, upstream in zip(encoder.fc_layer, reference.fc_layer):
        assert type(actual) is type(upstream)
        if isinstance(actual, nn.Linear):
            assert (actual.in_features, actual.out_features) == (upstream.in_features, upstream.out_features)
        elif isinstance(actual, nn.LeakyReLU):
            assert actual.negative_slope == upstream.negative_slope
            assert actual.inplace == upstream.inplace


def test_group_all_uses_raw_xyz_and_maximum_over_every_remaining_point():
    stage = GlobalSetAbstraction()
    stage.local_pointnet = nn.Identity()
    xyz = torch.tensor([[[2., 1., -4.], [3., -2., 5.], [9., 7., 0.]]])
    features = torch.zeros(1, 3, 256)
    features[:, 0, 0], features[:, 1, 1], features[:, 2, 2] = 11, 13, 17
    result = stage(xyz, features)
    expected = torch.cat((xyz, features), -1).max(1).values
    assert result.shape == (1, 259)
    torch.testing.assert_close(result, expected)
    torch.testing.assert_close(result[:, :3], torch.tensor([[9., 7., 5.]]))
    torch.testing.assert_close(result[:, 3:6], torch.tensor([[11., 13., 17.]]))


@pytest.mark.parametrize("variant", ["official_pc2cad", "legacy_transcad"])
def test_explicit_variant_checkpoint_roundtrip(tmp_path, variant):
    model = _tiny(variant).set_phase("point_regression").eval()
    assert model_config(model)["point_encoder_variant"] == variant
    checkpoint = tmp_path / "explicit.pt"
    torch.save({"schema": CHECKPOINT_SCHEMA, "method": "deepcad",
                "phase": model.phase, "config": model_config(model),
                "state_dict": model.state_dict()}, checkpoint)
    loaded, payload = load_checkpoint(checkpoint)
    assert loaded.config.point_encoder_variant == payload["config"]["point_encoder_variant"] == variant
    assert type(loaded.point_encoder) is type(model.point_encoder)
    for name, tensor in model.state_dict().items():
        assert torch.equal(tensor, loaded.state_dict()[name]), name
    points = torch.randn(1, 20, 6)
    torch.testing.assert_close(model.point_latent(points, points + .1),
                               loaded.point_latent(points, points + .1), rtol=0, atol=0)
    assert loaded.phase == "point_regression" and not loaded.autoencoder.training


def test_missing_variant_loads_legacy_without_rewriting_checkpoint_payload(tmp_path):
    model = _tiny("legacy_transcad").eval()
    config = asdict(model.config)
    del config["point_encoder_variant"]
    checkpoint = tmp_path / "historical.pt"
    torch.save({"schema": CHECKPOINT_SCHEMA, "method": "deepcad", "config": config,
                "state_dict": model.state_dict()}, checkpoint)
    loaded, payload = load_checkpoint(checkpoint)
    assert isinstance(loaded.point_encoder, PointNetPlusPlus)
    assert loaded.config.point_encoder_variant == "legacy_transcad"
    assert payload["config"] == config
    assert "point_encoder_variant" not in payload["config"]
    for name, tensor in model.state_dict().items():
        assert torch.equal(tensor, loaded.state_dict()[name]), name


def test_legacy_autoencoder_is_preserved_during_official_point_update():
    old = _tiny("legacy_transcad").eval()
    model = _tiny()
    model.autoencoder.load_state_dict(old.autoencoder.state_dict(), strict=True)
    model.set_phase("point_regression").train()
    commands = torch.tensor([[4, 2, 5, 3, 3, 3, 3, 3]])
    parameters = torch.full((1, 8, 16), -1, dtype=torch.long)
    parameters[0, 1, [0, 1, 4]] = torch.tensor([176, 128, 48])
    parameters[0, 2, 5:] = torch.tensor([128, 128, 128, 128, 128, 128, 64, 160, 128, 1, 0])
    with torch.no_grad():
        expected_latent = old.encode_cad(commands, parameters)
        torch.testing.assert_close(model.encode_cad(commands, parameters), expected_latent, rtol=0, atol=0)
    encoder_before = model.point_encoder.fc_layer[0].weight.detach().clone()
    optimizer = torch.optim.SGD((p for p in model.parameters() if p.requires_grad), lr=.01)
    points = torch.randn(1, 24, 6)
    loss = model.loss(commands, parameters, points, points + .1)["loss"]
    loss.backward()
    optimizer.step()
    assert torch.isfinite(loss)
    assert not torch.equal(model.point_encoder.fc_layer[0].weight, encoder_before)
    assert all(p.grad is None for p in model.autoencoder.parameters())
    for name, tensor in old.autoencoder.state_dict().items():
        assert torch.equal(tensor, model.autoencoder.state_dict()[name]), name
    with torch.no_grad():
        torch.testing.assert_close(model.encode_cad(commands, parameters), expected_latent, rtol=0, atol=0)


def test_unknown_point_encoder_variant_is_rejected():
    with pytest.raises(ValueError, match="point_encoder_variant"):
        _tiny("unknown")
