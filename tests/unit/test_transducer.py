import torch

from track_p.transducer import Transducer


def test_transducer_matrix_shape():
    t = Transducer(alphabet_size=64)
    assert t.logits.shape == (64, 64)


def test_forward_returns_valid_code_index():
    t = Transducer(alphabet_size=64)
    src_code = torch.tensor([5, 17, 42])
    dst_code = t.forward(src_code, hard=True)
    assert dst_code.shape == src_code.shape
    assert (dst_code >= 0).all() and (dst_code < 64).all()


def test_entropy_regularizer_nonzero_for_uniform_start():
    t = Transducer(alphabet_size=64)
    ent = t.entropy()
    # Uniform-ish init → high entropy per row → near log(64)
    assert ent.item() > 3.0  # log(64) ≈ 4.16


def test_eval_mode_hard_path_is_argmax_and_leaves_rng_untouched():
    torch.manual_seed(0)
    t = Transducer(alphabet_size=64).eval()  # near-uniform: sampling would differ
    src = torch.arange(64)
    before = torch.get_rng_state()
    out = t.forward(src, hard=True)
    assert out.dtype == torch.long
    assert torch.equal(out, t.logits.argmax(dim=-1))
    assert torch.equal(torch.get_rng_state(), before)


def test_training_mode_hard_path_still_samples_as_before():
    """Published runs never call .eval(): their draws must not change."""
    torch.manual_seed(0)
    t = Transducer(alphabet_size=64)
    src = torch.arange(64)
    torch.manual_seed(1)
    out = t.forward(src, hard=True)
    state = torch.get_rng_state()
    torch.manual_seed(1)
    expected = torch.nn.functional.gumbel_softmax(
        t.logits[src], tau=1.0, hard=True).argmax(dim=-1)
    assert torch.equal(out, expected)
    assert torch.equal(torch.get_rng_state(), state)
    assert not torch.equal(out, t.logits.argmax(dim=-1))


def test_eval_mode_keeps_soft_path_stochastic():
    torch.manual_seed(0)
    t = Transducer(alphabet_size=64).eval()
    src = torch.arange(4)
    assert not torch.equal(t.forward(src, hard=False), t.forward(src, hard=False))
