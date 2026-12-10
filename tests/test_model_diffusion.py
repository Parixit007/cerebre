import torch

from cerebre.config import ModelConfig
from cerebre.diffusion import corrupt, diffusion_loss, fixed_grid_t, sample_t
from cerebre.model import CerebreDenoiser
from cerebre.special_tokens import MASK_ID, PAD_ID

TINY = ModelConfig(vocab_size=64, d_model=64, n_layers=2, n_heads=4, max_seq_len=32)


def test_default_is_700m():
    with torch.device("meta"):
        m = CerebreDenoiser(ModelConfig())
    n = m.num_params()
    assert 700e6 < n < 710e6, n


def test_shapes_and_never_predict_mask():
    m = CerebreDenoiser(TINY).eval()
    x = torch.randint(8, 64, (2, 16))
    full = m(x)
    assert full.shape == (2, 16, 64)
    assert torch.isinf(full[..., MASK_ID]).all()
    assert m(x, positions=slice(4, 12)).shape == (2, 8, 64)


def test_attention_is_bidirectional():
    torch.manual_seed(0)
    m = CerebreDenoiser(TINY).eval()
    x = torch.randint(8, 64, (1, 16))
    y = x.clone()
    y[0, -1] = (x[0, -1] + 1 - 8) % 56 + 8  # change only the LAST token
    with torch.no_grad():
        a, b = m(x)[0, 0], m(y)[0, 0]
    assert not torch.allclose(a, b), "position 0 must see the future (non-causal)"


def test_padding_invariance():
    torch.manual_seed(0)
    m = CerebreDenoiser(TINY).eval()
    x = torch.randint(8, 64, (1, 10))
    xp = torch.cat([x, torch.full((1, 6), PAD_ID)], dim=1)
    kp = torch.cat([torch.ones(1, 10, dtype=torch.bool), torch.zeros(1, 6, dtype=torch.bool)], 1)
    with torch.no_grad():
        a = m(x)[0]
        b = m(xp, key_padding=kp)[0, :10]
    assert torch.allclose(a, b, atol=1e-5)


def test_mask_rate_matches_t_and_respects_maskable():
    g = torch.Generator().manual_seed(0)
    x0 = torch.randint(8, 64, (4, 4000))
    t = torch.tensor([0.1, 0.4, 0.7, 0.95])
    maskable = torch.ones_like(x0, dtype=torch.bool)
    maskable[:, :1000] = False  # "prompt"
    xt, m = corrupt(x0, t, maskable, g)
    assert not m[:, :1000].any()
    rate = m[:, 1000:].float().mean(1)
    assert torch.allclose(rate, t, atol=0.03), rate
    assert (xt[m] == MASK_ID).all() and (xt[~m] == x0[~m]).all()


def test_t_sampling_range():
    t = sample_t(64, 1e-3, "cpu", torch.Generator().manual_seed(1))
    assert t.min() >= 1e-3 and t.max() <= 1.0
    assert (t.sort().values.diff() > 0).all()  # stratified: distinct
    g = fixed_grid_t(8, 1e-3, "cpu")
    assert torch.allclose(g, fixed_grid_t(8, 1e-3, "cpu"))


def test_overfit_tiny_batch():
    torch.manual_seed(0)
    m = CerebreDenoiser(TINY)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    x0 = torch.randint(8, 64, (4, 16))
    g = torch.Generator().manual_seed(0)
    first = last = None
    for step in range(300):
        t = sample_t(4, 1e-3, "cpu", g)
        xt, mk = corrupt(x0, t, torch.ones_like(x0, dtype=torch.bool), g)
        loss, st = diffusion_loss(m(xt), x0, mk, t, torch.full((4,), 16), weighting="none")
        opt.zero_grad()
        loss.backward()
        opt.step()
        first = first if first is not None else st["masked_ce"].item()
    # Evaluate at moderate noise: enough context survives to identify which sequence it is.
    # (At t≈1 even a perfect model has ~log(4) nats of irreducible uncertainty.)
    m.eval()
    with torch.no_grad():
        t = torch.full((4,), 0.3)
        xt, mk = corrupt(x0, t, torch.ones_like(x0, dtype=torch.bool), torch.Generator().manual_seed(9))
        _, st = diffusion_loss(m(xt), x0, mk, t, torch.full((4,), 16))
        last = st["masked_ce"].item()
    assert last < 0.25 * first, (first, last)


def test_loss_ignores_unmasked_special_targets():
    # Unmasked positions may hold ids with -inf logits (e.g. <bos>); they must not produce NaN.
    from cerebre.special_tokens import BOS_ID
    m = CerebreDenoiser(TINY)
    x0 = torch.randint(8, 64, (2, 8))
    x0[:, 0] = BOS_ID
    mk = torch.zeros_like(x0, dtype=torch.bool)
    mk[:, 3:] = True
    loss, _ = diffusion_loss(m(x0), x0, mk, torch.tensor([0.5, 0.9]), torch.tensor([5, 5]))
    assert torch.isfinite(loss)
    loss.backward()


def test_sampler_keeps_prompt_and_terminates():
    from cerebre.diffusion.sampler import SampleConfig, generate
    torch.manual_seed(0)
    m = CerebreDenoiser(ModelConfig(vocab_size=64, d_model=64, n_layers=2, n_heads=4, max_seq_len=128)).eval()
    ctx = [3, 5, 10, 11, 12, 6]
    trace = []
    out = generate(m, ctx, SampleConfig(gen_len=40, steps=20, block_len=16, seed=0), "cpu", trace)
    assert len(out) <= 40 and MASK_ID not in out
    assert all(len(f) == 40 for f in trace)
    # every step commits >= 1 token, so a 40-token canvas finishes within its step budget
    assert MASK_ID not in trace[-1]
