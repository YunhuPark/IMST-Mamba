"""The published GRU-D (src/models/grud_paper.py) against an independent implementation, PyPOTS."""
import pytest
import torch

from src.models.grud_paper import GRUDPaper, build_model, paper_deltas

B, T, F, H = 3, 9, 5, 16


@pytest.fixture
def data():
    torch.manual_seed(3)
    m = (torch.rand(B, T, F) > 0.6).float()
    m[:, :, 0] = 0  # a feature that is never observed
    return torch.randn(B, T, F) * m, m


def test_deltas_match_the_paper_definition_by_hand():
    m = torch.tensor([[1.0], [0.0], [0.0], [1.0], [0.0]]).unsqueeze(0)
    hours = torch.tensor([[0.0, 1.0, 2.0, 1.0, 1.0]])
    assert paper_deltas(m, hours).flatten().tolist() == [0, 1, 3, 4, 1]
    assert paper_deltas(torch.zeros_like(m), hours).flatten().tolist() == [0, 1, 3, 4, 5]  # never observed: since the start


def test_same_hidden_states_as_pypots(data):
    backbone_module = pytest.importorskip("pypots.nn.modules.grud.backbone")
    x, m = data
    ours = GRUDPaper(n_features=F, hidden_size=H).eval()
    ours.x_mean = torch.randn(F)
    ref = backbone_module.BackboneGRUD(T, F, H).eval()
    ref.rnn_cell.load_state_dict(ours.cell.state_dict())
    ref.temp_decay_h.load_state_dict(ours.decay_h.state_dict())
    ref.temp_decay_x.W.data = torch.diag(ours.decay_x.W.data)
    ref.temp_decay_x.b.data = ours.decay_x.b.data

    deltas = paper_deltas(m, torch.ones(B, T))
    filled, last = [], ours.x_mean.expand(B, F)
    for t in range(T):
        last = torch.where(m[:, t] > 0.5, x[:, t], last)
        filled.append(last)
    with torch.no_grad():
        states = ours.hidden_states(x, m, deltas)
        before_step, final = ref(x, m, deltas, ours.x_mean, torch.stack(filled, 1))
        torch.testing.assert_close(states[:, -1], final)
        # PyPOTS records the decayed state BEFORE reading step t, i.e. our state after t-1, decayed
        torch.testing.assert_close(states[:, :-1] * ours.decay_h(deltas[:, 1:]), before_step[:, 1:])


def test_deltas_match_pypots(data):
    delta_module = pytest.importorskip("pypots.data.utils")
    _, m = data
    torch.testing.assert_close(paper_deltas(m, torch.ones(B, T)), delta_module._parse_delta_torch(m))


def test_hidden_state_decays_with_the_gap(data):
    """The property the project's own variant (grud.py) does not have."""
    model = GRUDPaper(n_features=F, hidden_size=H)
    model.decay_h.W.data.fill_(0.5)
    model.decay_h.b.data.zero_()
    assert torch.allclose(model.decay_h(torch.zeros(1, F)), torch.ones(1, H))
    assert model.decay_h(torch.full((1, F), 10.0)).max() < 1e-6


def test_output_contract_and_gradients():
    model = build_model({"model": {"n_features": F, "hidden_size": H}})
    mask = torch.ones(B, T, dtype=torch.bool)
    mask[0, 4:] = False
    out = model(torch.randn(B, T, F), torch.ones(B, T, F), torch.ones(B, T), torch.zeros(B, T, F), mask)["logit_sepsis"]
    assert out.shape == (B, T, 1) and (out[0, 4:] == 0).all()
    out.sum().backward()
    assert all(p.grad is not None for p in model.parameters())
