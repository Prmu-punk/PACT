import torch

from openwam.model.consistency.geolam import GeoLAMFDM, GeoLAMIDM


def test_isolated_geolam_idm_and_fdm_contracts():
    kwargs = {
        "feature_dim": 24,
        "state_dim": 32,
        "action_dim": 10,
        "action_horizon": 4,
        "num_tokens": 16,
        "heads": 4,
        "state_depth": 1,
    }
    current = torch.randn(2, 16, 24)
    future = torch.randn(2, 16, 24)
    actions = torch.randn(2, 4, 10)

    idm = GeoLAMIDM(**kwargs, idm_depth=2, query_depth=1)
    idm_out = idm(current, future)
    assert idm_out.actions.shape == (2, 4, 10)
    assert idm_out.action_tokens.shape == (2, 4, 32)
    assert idm_out.transition_tokens.shape == (2, 16, 32)

    fdm = GeoLAMFDM(**kwargs, fdm_depth=2, self_attn_every=2)
    fdm_out = fdm(current, actions)
    assert fdm_out.predicted_features.shape == current.shape
    assert fdm_out.feature_delta.shape == current.shape
    assert fdm_out.action_tokens.shape == (2, 4, 32)
