"""Kiểm tra gradient của bộ autodiff NumPy bằng sai phân hữu hạn trung tâm.

Chạy:  python -m pytest tests -q      (hoặc: python tests/test_autograd.py)
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from odelstm.autograd import Tensor, clip_grad_norm  # noqa: E402
from odelstm.models import (GRUForecaster, LatentODE, gaussian_nll, kl_std_normal,  # noqa: E402
                            odesolve, ODEFunc)


def numgrad(loss_fn, params, eps=1e-6, k=12, rng=np.random.default_rng(0)):
    """So sánh gradient giải tích với sai phân hữu hạn tại k vị trí ngẫu nhiên mỗi tham số."""
    loss = loss_fn()
    for p in params:
        p.grad = None
    loss.backward()
    worst = 0.0
    for p in params:
        g = p.grad.copy()
        flat = p.data.reshape(-1)
        for idx in rng.choice(flat.size, size=min(k, flat.size), replace=False):
            old = flat[idx]
            flat[idx] = old + eps
            lp = float(loss_fn().data)
            flat[idx] = old - eps
            lm = float(loss_fn().data)
            flat[idx] = old
            num = (lp - lm) / (2 * eps)
            ana = g.reshape(-1)[idx]
            rel = abs(num - ana) / max(1e-3, abs(num) + abs(ana))   # sai số tương đối, sàn 1e-3 cho gradient rất nhỏ
            worst = max(worst, rel)
    return worst


def _data(B=3, T=5, seed=0):
    r = np.random.default_rng(seed)
    x = r.normal(size=(B, T, 1))
    mask = (r.uniform(size=(B, T)) > 0.2).astype(float)
    mask[:, -1] = 1
    times = np.array([0.1, 0.25, 0.35, 0.5, 1.0])[:T]
    return x, mask, times


def test_elementwise_ops():
    r = np.random.default_rng(1)
    a = Tensor(r.normal(size=(4, 3)), requires_grad=True)
    b = Tensor(r.normal(size=(3,)), requires_grad=True)
    W = Tensor(r.normal(size=(3, 2)), requires_grad=True)
    f = lambda: ((((a * b).tanh() @ W).sigmoid() + (a.elu() @ W).relu()).exp().log().pow(2.0)
                 + (a[:, 1:2] * 3.0).abs()).sum()
    assert numgrad(f, [a, b, W]) < 1e-5


def test_latent_ode_variants():
    x, mask, times = _data()
    ts = np.array([0.0, 0.1, 0.25, 0.35, 0.5, 1.0, 2.0])
    xd = np.concatenate([np.zeros((3, 1, 1)), x, np.zeros((3, 1, 1))], 1)
    md = np.concatenate([np.zeros((3, 1)), mask, np.ones((3, 1))], 1)
    static = np.random.default_rng(2).normal(size=(3, 2))
    for enc in ("rnn", "lstm", "lstm_author"):
        for sd in (0, 2):
            m = LatentODE(1, 3, 4, 5, 5, encoder=enc, static_dim=sd, seed=3, enc_max_step=0.1)

            def loss():
                m.rng_eps = np.random.default_rng(7)   # cùng nhiễu eps mỗi lần gọi
                xh, mu, lv = m.forward(x, mask, times, ts, static if sd else None, t0=0.0)
                return gaussian_nll(xh, xd, md, 0.3) + kl_std_normal(mu, lv)
            err = numgrad(loss, m.parameters(), k=4)
            assert err < 1e-4, (enc, sd, err)


def test_gru():
    x, mask, times = _data()
    y = np.random.default_rng(4).normal(size=(3, 2))
    m = GRUForecaster(1, 4, 2, static_dim=2, seed=1)
    s = np.random.default_rng(5).normal(size=(3, 2))
    loss = lambda: ((m(x, mask, times, s) - Tensor(y)).abs()).sum()
    assert numgrad(loss, m.parameters(), k=4) < 1e-4


def test_rk4_accuracy():
    """RK4 trên dz/dt = -z phải cho exp(-t) với sai số rất nhỏ."""
    class F:
        nfe = 0

        def __call__(self, z):
            return -z
    y = odesolve(F(), Tensor(np.ones((1, 1))), [0.0, 1.0, 2.0], max_step=0.05)
    assert abs(y[-1].data[0, 0] - np.exp(-2.0)) < 1e-6


def test_clip():
    p = Tensor(np.ones(4), requires_grad=True)
    p.grad = np.full(4, 10.0)
    n = clip_grad_norm([p], 2.0)
    assert abs(n - 20.0) < 1e-9 and abs(np.linalg.norm(p.grad) - 2.0) < 1e-5


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("OK", name)
