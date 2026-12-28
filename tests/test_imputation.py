"""What the models are fed: the current measurement at the step it is made, then a decay from it towards the (z-scored) mean, 0."""
import torch

from src.models.imst_mamba import IMSTMamba
from src.utils.challenge_utils import N_FEATURES


def small_model():
    torch.manual_seed(3)
    return IMSTMamba(d_model=32, d_state=8, n_layers=2, d_miss=4, d_time=8, dropout=0).eval()


def imputed_values(model, x, m):
    seen = {}
    hook = model.temporal_decay.register_forward_hook(lambda _, __, out: seen.update(x=out[0]))
    hours = torch.full_like(x, 1e6)  # never observed
    for t in range(x.shape[1]):
        previous = hours[:, t - 1] + 1 if t else hours[:, 0]
        hours[:, t] = torch.where(m[:, t] > 0.5, torch.zeros(()), previous)
    B, T, _ = x.shape
    model(x, m, torch.ones(B, T), torch.log1p(hours), torch.ones(B, T, dtype=torch.bool))
    hook.remove()
    return seen["x"]


def test_observed_value_is_used_when_measured_and_then_decays():
    model = small_model()
    x, m = torch.zeros(1, 6, N_FEATURES), torch.zeros(1, 6, N_FEATURES)
    x[0, 1, 0], m[0, 1, 0] = 3.0, 1  # one measurement, at hour 1
    values = imputed_values(model, x, m)[0, :, 0]
    assert values[0] == 0                      # nothing known yet: the mean
    assert values[1] == 3.0                    # the hour it was measured, not one hour later
    assert (values[2:] > 0).all()              # still remembered hours later
    assert (values[1:-1] > values[2:]).all()   # and fading towards the mean
    assert (imputed_values(model, x, m)[0, :, 1:] == 0).all()


def test_imst_mamba_does_not_see_the_future():
    model = small_model()
    torch.manual_seed(5)
    x, m = torch.randn(2, 10, N_FEATURES), (torch.rand(2, 10, N_FEATURES) > 0.5).float()
    s, dt, mask = torch.rand(2, 10, N_FEATURES), torch.ones(2, 10), torch.ones(2, 10, dtype=torch.bool)
    with torch.no_grad():
        full = model(x * m, m, dt, s, mask)["logit_sepsis"]
        changed = x.clone()
        changed[:, 6:] = 50
        other = model(changed * m, m, dt, s, mask)["logit_sepsis"]
    torch.testing.assert_close(full[:, :6], other[:, :6], rtol=1e-5, atol=1e-6)
    assert not torch.allclose(full[:, 6:], other[:, 6:])
