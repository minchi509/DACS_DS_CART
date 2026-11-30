"""Latent ODE với bộ mã hóa ODE-RNN hoặc ODE-LSTM (Coelho et al. 2024), và GRU so sánh.

Ký hiệu (theo bài báo):
- Bộ mã hóa đọc chuỗi NGƯỢC thời gian. Giữa hai lần đo, trạng thái ẩn h tiến hóa theo
  Neural ODE: h'_i = ODESolve(f_enc, h_{i+1}, t_{i+1} -> t_i). Tại lần đo, cập nhật bằng ô
  RNN (ODE-RNN) hoặc ô LSTM có bộ nhớ C (ODE-LSTM).
- Từ trạng thái cuối, mạng g cho (mu, log sigma^2) của q(z0 | x); z0 = mu + sigma * eps.
- Bộ giải mã: z(t) = ODESolve(f_dec, z0, t0 -> t), x_hat(t) = MLP(z(t)).

Hai biến thể LSTM:
- ``lstm``        : LSTM chuẩn (công thức (12) trong bài báo), 4 cổng có trọng số riêng,
                    ô ứng viên dùng tanh.
- ``lstm_author`` : đúng như mã GitHub của tác giả: cả 4 cổng dùng CHUNG một lớp i2h
                    và ô ứng viên dùng sigmoid (nên i = f = o = C~). Giữ lại để tái hiện.
"""
from __future__ import annotations

import numpy as np

from .autograd import Linear, Module, Tensor, concat, where


class ODEFunc(Module):
    """f(z) = MLP với ELU (giống LatentODEfunc của tác giả)."""

    def __init__(self, dim, hidden, rng, n_layers=3):
        self.layers = [Linear(dim, hidden, rng)]
        for _ in range(n_layers - 2):
            self.layers.append(Linear(hidden, hidden, rng))
        self.layers.append(Linear(hidden, dim, rng))
        self.nfe = 0

    def __call__(self, z):
        self.nfe += 1
        h = z
        for k, L in enumerate(self.layers):
            h = L(h)
            if k < len(self.layers) - 1:
                h = h.elu()
        return h


def rk4_step(f, y, dt):
    """Một bước Runge-Kutta bậc 4 quy tắc 3/8 (giống method='rk4' của torchdiffeq)."""
    k1 = f(y)
    k2 = f(y + k1 * (dt / 3.0))
    k3 = f(y + (k2 - k1 * (1.0 / 3.0)) * dt)
    k4 = f(y + (k1 - k2 + k3) * dt)
    return y + (k1 + k2 * 3.0 + k3 * 3.0 + k4) * (dt / 8.0)


def odesolve(f, y0, ts, max_step=None):
    """Giải dz/dt = f(z) tại các thời điểm ts (ts[0] là thời điểm của y0).

    Mỗi khoảng [t_k, t_{k+1}] được chia đều thành ceil(|dt|/max_step) bước RK4.
    Trả về danh sách trạng thái tại từng ts."""
    out = [y0]
    y = y0
    for a, b in zip(ts[:-1], ts[1:]):
        dt = float(b - a)
        n = 1 if max_step is None else max(1, int(np.ceil(abs(dt) / max_step - 1e-9)))
        h = dt / n
        for _ in range(n):
            y = rk4_step(f, y, h)
        out.append(y)
    return out


class RNNCell(Module):
    def __init__(self, obs_dim, hidden, rng):
        self.i2h = Linear(obs_dim + hidden, hidden, rng)

    def __call__(self, x, h, c=None):
        return self.i2h(concat([x, h])).tanh(), None


class LSTMCell(Module):
    """LSTM chuẩn: [I, F, O, C~] = [sigma, sigma, sigma, tanh](W [x, h'] + b)."""

    def __init__(self, obs_dim, hidden, rng, forget_bias=1.0):
        self.n = hidden
        self.i2h = Linear(obs_dim + hidden, 4 * hidden, rng)
        self.i2h.b.data[hidden:2 * hidden] += forget_bias

    def __call__(self, x, h, c):
        n = self.n
        a = self.i2h(concat([x, h]))
        i, f, o = a[:, :n].sigmoid(), a[:, n:2 * n].sigmoid(), a[:, 2 * n:3 * n].sigmoid()
        g = a[:, 3 * n:].tanh()
        c = f * c + i * g
        return o * c.tanh(), c


class AuthorLSTMCell(Module):
    """Ô LSTM đúng như mã nguồn tác giả (dùng chung i2h cho mọi cổng, ứng viên = sigmoid)."""

    def __init__(self, obs_dim, hidden, rng):
        self.i2h = Linear(obs_dim + hidden, hidden, rng)

    def __call__(self, x, h, c):
        s = self.i2h(concat([x, h])).sigmoid()
        c = s * c + s * s            # f*c + i*c_tilde với f = i = c_tilde = s
        return s * c.tanh(), c       # o = s


class LatentODE(Module):
    def __init__(self, obs_dim=1, latent_dim=4, enc_hidden=16, ode_hidden=16, dec_hidden=16,
                 encoder="lstm", static_dim=0, static_hidden=8, share_func=False, seed=0,
                 enc_max_step=None, dec_max_step=None, author_time=False):
        rng = np.random.default_rng(seed)
        self.rng_eps = np.random.default_rng(seed + 12345)
        self.latent_dim, self.enc_hidden = latent_dim, enc_hidden
        self.encoder = encoder
        self.share_func = share_func
        self.author_time = author_time
        self.func = ODEFunc(latent_dim, ode_hidden, rng)            # bộ giải mã
        if share_func:
            assert enc_hidden == latent_dim, "mã tác giả dùng chung f nên enc_hidden = latent_dim"
            self.enc_func = None
        else:
            self.enc_func = ODEFunc(enc_hidden, ode_hidden, rng)
        cell = {"rnn": RNNCell, "lstm": LSTMCell, "lstm_author": AuthorLSTMCell}[encoder]
        self.cell = cell(obs_dim, enc_hidden, rng)
        self.static_dim = static_dim
        if static_dim:
            self.s_emb = Linear(static_dim, static_hidden, rng)
            self.h2o = Linear(enc_hidden + static_hidden, 2 * latent_dim, rng)
        else:
            self.h2o = Linear(enc_hidden, 2 * latent_dim, rng)
        self.dec1 = Linear(latent_dim, dec_hidden, rng)
        self.dec2 = Linear(dec_hidden, obs_dim, rng)
        self.enc_max_step, self.dec_max_step = enc_max_step, dec_max_step

    # ------------------------------------------------------------------ mã hóa
    def encode(self, x, mask, times, static=None, t0=None):
        """x: (B, T, D) mảng numpy; mask: (B, T) 1 = có quan sát; times: (T,) tăng dần."""
        B, T, D = x.shape
        fenc = self.func if self.share_func else self.enc_func
        h = Tensor(np.zeros((B, self.enc_hidden)))
        c = Tensor(np.zeros((B, self.enc_hidden)))
        t_prev = times[-1]
        for i in reversed(range(T)):
            if self.author_time:
                # mã tác giả: odeint(func, h, [i-1, i]) -> luôn tích phân thuận 1 đơn vị chỉ số
                h = odesolve(fenc, h, [0.0, 1.0])[-1]
            elif i < T - 1:
                h = odesolve(fenc, h, [t_prev, times[i]], self.enc_max_step)[-1]
            xi = Tensor(x[:, i, :])
            hn, cn = self.cell(xi, h, c)
            m = mask[:, i:i + 1]
            h = where(m, hn, h)                     # thiếu quan sát -> giữ trạng thái ODE
            if cn is not None:
                c = where(m, cn, c)
            t_prev = times[i]
        if t0 is not None and not self.author_time and t0 != times[0]:
            h = odesolve(fenc, h, [times[0], t0], self.enc_max_step)[-1]
        if self.static_dim:
            s = self.s_emb(Tensor(static)).tanh()
            out = self.h2o(concat([h, s]))
        else:
            out = self.h2o(h)
        L = self.latent_dim
        return out[:, :L], out[:, L:]

    # ------------------------------------------------------------------ giải mã
    def decode(self, z0, ts):
        zs = odesolve(self.func, z0, ts, self.dec_max_step)
        return [self.dec2(self.dec1(z).relu()) for z in zs]

    def forward(self, x, mask, times, ts_dec, static=None, sample=True, t0=None):
        mu, logvar = self.encode(x, mask, times, static, t0)
        if sample:
            eps = Tensor(self.rng_eps.standard_normal(mu.shape))
            z0 = mu + eps * (logvar * 0.5).exp()
        else:
            z0 = mu
        return self.decode(z0, ts_dec), mu, logvar


def gaussian_nll(xhat_list, x, mask, noise_std):
    """-log p(x | z) với nhiễu Gauss cố định, chỉ tính ở điểm có quan sát.

    x: (B, T, D), mask: (B, T). Trả về tổng theo thời gian & chiều, trung bình theo lô."""
    const = 0.5 * np.log(2 * np.pi) + np.log(noise_std)
    tot = None
    for k, xh in enumerate(xhat_list):
        m = mask[:, k:k + 1]
        d = (xh - Tensor(x[:, k, :])) * (1.0 / noise_std)
        term = ((d * d) * 0.5 + const) * Tensor(m)
        s = term.sum()
        tot = s if tot is None else tot + s
    return tot * (1.0 / x.shape[0])


def kl_std_normal(mu, logvar):
    """KL( N(mu, sigma^2) || N(0, I) ), tổng theo chiều, trung bình theo lô."""
    kl = (logvar.exp() + mu * mu - logvar - 1.0) * 0.5
    return kl.sum() * (1.0 / mu.shape[0])


class GRUForecaster(Module):
    """GRU rời rạc (có đưa khoảng cách thời gian Δt làm đầu vào) -> dự báo trực tiếp các mốc tương lai."""

    def __init__(self, obs_dim=1, hidden=16, n_out=2, static_dim=0, static_hidden=8, seed=0):
        rng = np.random.default_rng(seed)
        self.n = hidden
        d_in = obs_dim + 1
        self.zr = Linear(d_in + hidden, 2 * hidden, rng)
        self.hh = Linear(d_in + hidden, hidden, rng)
        self.static_dim = static_dim
        if static_dim:
            self.s_emb = Linear(static_dim, static_hidden, rng)
            self.out = Linear(hidden + static_hidden, n_out, rng)
        else:
            self.out = Linear(hidden, n_out, rng)

    def __call__(self, x, mask, times, static=None):
        B, T, D = x.shape
        h = Tensor(np.zeros((B, self.n)))
        t_last = np.full((B, 1), times[0])
        for i in range(T):
            dt = (times[i] - t_last) / 30.0
            inp = Tensor(np.concatenate([x[:, i, :], dt], axis=1))
            a = self.zr(concat([inp, h])).sigmoid()
            z, r = a[:, :self.n], a[:, self.n:]
            hc = self.hh(concat([inp, r * h])).tanh()
            hn = z * h + (1.0 - z) * hc
            m = mask[:, i:i + 1]
            h = where(m, hn, h)
            t_last = np.where(m > 0, times[i], t_last)
        if self.static_dim:
            h = concat([h, self.s_emb(Tensor(static)).tanh()])
        return self.out(h)
