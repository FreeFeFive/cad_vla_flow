"""Check that point features are gathered only after full-cloud encoding."""
from types import SimpleNamespace

import pytest
import torch

from minimal_cad.data import configure_legacy, sample_encoded_indices


@pytest.mark.parametrize("method", ["random", "fps"])
def test_sampling_is_nested_and_masks_padding(method):
    points = torch.arange(18, dtype=torch.float32).reshape(6, 3)
    item = {
        "point_mask": torch.ones(6, dtype=torch.bool),
        "current_points": points,
        "goal_points": points[:4],
        "goal_point_mask": torch.tensor([True, False, True, False]),
    }
    small = sample_encoded_indices(item, 2, 123, method=method)
    large = sample_encoded_indices(item, 5, 123, method=method)
    for smaller, larger in zip(small, large):
        torch.testing.assert_close(smaller, larger[:2])
    assert len(set(large[0].tolist())) == 5
    assert set(large[1][:2].tolist()) == {0, 2}
    assert large[1][2:].tolist() == [-1, -1, -1]


def test_backbone_has_access_to_unsampled_neighbours():
    configure_legacy()
    from cad_vla_flow.face_selection_ablation import FaceSelectionAblationModel

    def encode(points, normals, mask):
        assert points.shape == normals.shape == (1, 3, 3)
        assert mask.tolist() == [[True, True, True]]
        return points + points.mean(dim=1, keepdim=True)

    def summarize(features, mask):
        assert mask.tolist() == [[True, False]]
        return features, features[:, :1]

    model = SimpleNamespace(surface_encoder=SimpleNamespace(backbone=encode, summarize=summarize))
    points = torch.tensor([[[0., 0., 0.], [0., 3., 0.], [0., 0., 6.]]])
    features, summary, valid = FaceSelectionAblationModel._sample_encoded_surface(
        model, points, torch.zeros_like(points), torch.ones((1, 3), dtype=torch.bool),
        torch.tensor([[0, -1]]),
    )
    torch.testing.assert_close(features, torch.tensor([[[0., 1., 2.], [0., 0., 0.]]]))
    torch.testing.assert_close(summary, features[:, :1])
    assert valid.tolist() == [[True, False]]
