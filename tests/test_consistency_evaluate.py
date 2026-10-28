import torch

from scripts.consistency.evaluate import feature_metrics


def test_identical_features():
    features = torch.randn(3, 256, 8)
    metrics = feature_metrics(features, features)
    for name, values in metrics.items():
        assert torch.allclose(torch.tensor(values), torch.zeros(3), atol=1e-6), name


def test_metrics_exclude_padding_and_boundary():
    target = torch.randn(2, 16, 16, 8)
    prediction = target.clone()
    prediction[:, 10] += 100
    prediction[:, 11:, 8:] += 100
    metrics = feature_metrics(prediction.flatten(1, 2), target.flatten(1, 2))
    assert metrics["mse_mean"] == [0.0, 0.0]
    prediction[:, 11:, :8] += 2
    metrics = feature_metrics(prediction.flatten(1, 2), target.flatten(1, 2))
    assert metrics["mse_head"] == [0.0, 0.0]
    assert metrics["mse_wrist"] == [4.0, 4.0]
    assert metrics["mse_mean"] == [2.0, 2.0]
