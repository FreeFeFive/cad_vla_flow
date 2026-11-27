import torch

from external_baselines.deepcad import DeepCADConfig, DeepCADContinuation
from external_baselines.native_codec import ARGUMENT_MASK


def _model():
    torch.set_num_threads(2)
    return DeepCADContinuation(DeepCADConfig(width=32, latent_width=32,
        encoder_layers=1, decoder_layers=1, heads=4, feedforward=64,
        dropout=0, max_length=8))


def _cad():
    commands = torch.tensor([[4, 2, 5, 3, 3, 3, 3, 3]])
    parameters = torch.full((1, 8, 16), -1, dtype=torch.long)
    parameters[0, 1, [0, 1, 4]] = torch.tensor([176, 128, 48])
    parameters[0, 2, 5:] = torch.tensor([128, 128, 128, 128, 128, 128, 64, 160, 128, 1, 0])
    return commands, parameters


def test_official_ae_loss_and_native_classes():
    model = _model()
    commands, parameters = _cad()
    output = model.autoencoder(commands, parameters)
    assert output["args_logits"].shape == (1, 8, 16, 257)
    loss = model.loss(commands, parameters)["loss"]
    loss.backward()
    assert torch.isfinite(loss)
    assert any(p.grad is not None for p in model.autoencoder.parameters())
    assert all(p.grad is None for p in model.point_encoder.parameters())


def test_two_stage_freeze_and_point_only_generation():
    model = _model().set_phase("point_regression").train()
    assert not model.autoencoder.training
    assert not any(p.requires_grad for p in model.autoencoder.parameters())
    commands, parameters = _cad()
    points = torch.randn(1, 24, 6)
    loss = model.loss(commands, parameters, points, points + .1,
                      task_tokens=torch.tensor([[1, 2, 0]]))["loss"]
    loss.backward()
    assert torch.isfinite(loss)
    assert any(p.grad is not None for p in model.point_encoder.parameters())
    assert all(p.grad is None for p in model.autoencoder.parameters())
    sampled = model.eval().sample(points, points + .1)
    assert sampled["commands"].shape == (1, 8)
    assert sampled["parameters"].shape == (1, 8, 16)
    mask = torch.tensor(ARGUMENT_MASK)[sampled["commands"]]
    assert (sampled["parameters"][~mask] == -1).all()
