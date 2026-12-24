"""Bản tổng quát của src/odelstm/cart_forecast.py: ngày đầu vào/đầu ra là tham số.

Code cũ cố định IN_DAYS = (3, 7, 10, 14, 21, 30), OUT_DAYS = (60, 90) và chỉ số Z[:, :6], Z[:, 6:8].
Ở đây mọi hàm nhận in_days/out_days, nên chạy được cho Stanford (D7, D14 -> D21, D28) và VinCART.
Vòng lặp huấn luyện, hàm mất mát, mô hình và siêu tham số giữ nguyên như code cũ (kênh CAR-T, D = 1).
Thêm: huấn luyện tiếp từ một mô hình có sẵn (fine-tune) với bộ chuẩn hoá cố định, và dự báo
tại thời điểm đầu ra khác lúc huấn luyện (Latent ODE có thời gian liên tục).
"""
from __future__ import annotations

import numpy as np

from odelstm.autograd import Adam, Tensor, clip_grad_norm, grad_norm
from odelstm.models import GRUForecaster, LatentODE, gaussian_nll, kl_std_normal
from odelstm.cart_forecast import CONFIGS  # noqa: F401  (dùng chung cấu hình với code cũ)


def baseline_preds(Ytr, xte, in_days, out_days, out_days_pred=None):
    """Ytr: (n, k_in + k_out) log10 CAR-T; xte: (k_in,). Giống cart_forecast.baseline_preds.

    out_days_pred: ngày cần dự báo cho BN kiểm tra (mặc định = out_days). Tỉ lệ trung bình và
    trung bình quần thể dùng mức của tập huấn luyện tại out_days (không nội suy)."""
    k = len(in_days)
    in_days, out_days = np.asarray(in_days, float), np.asarray(out_days, float)
    od = out_days if out_days_pred is None else np.asarray(out_days_pred, float)
    obs = np.where(~np.isnan(xte))[0]
    last_idx = obs[-1]
    last = xte[last_idx]
    locf = np.full(len(od), last)
    delta = np.nanmean(Ytr[:, k:] - Ytr[:, [last_idx]], axis=0)
    ratio = last + delta
    if len(obs) >= 2:
        a, b = obs[-2], obs[-1]
        slope = (xte[b] - xte[a]) / (in_days[b] - in_days[a])
        lin = xte[b] + slope * (od - in_days[b])
    else:
        lin = np.full(len(od), np.nan)
    popmean = np.nanmean(Ytr[:, k:], axis=0)
    return {"LOCF (giữ điểm cuối)": locf, "Tỉ lệ trung bình": ratio, "Ngoại suy log-tuyến tính": lin,
            "Trung bình quần thể": popmean}


def make_scaler(Ytr):
    return float(np.nanmean(Ytr)), float(np.nanstd(Ytr))


def fit(cfg, Ytr, in_days, out_days, seed=0, niters=400, lr=0.01, noise_std=0.25, latent_dim=4,
        hidden=8, ode_hidden=16, weight_decay=1e-4, tscale=30.0, model=None, scaler=None):
    """Huấn luyện (hoặc huấn luyện tiếp nếu truyền model) trên Ytr (n, k_in + k_out).

    Trả về (model, scaler, diag). scaler = (mu, sd) của tập huấn luyện đầu tiên (giữ khi fine-tune)."""
    in_days, out_days = np.asarray(in_days, float), np.asarray(out_days, float)
    k = len(in_days)
    scaler = make_scaler(Ytr) if scaler is None else scaler
    mu, sd = scaler
    Z = ((Ytr - mu) / sd)[..., None]
    zin = Z[:, :k]
    mtr = (~np.isnan(zin[..., 0])).astype(float)
    zin = np.nan_to_num(zin)
    ztar = np.nan_to_num(Z[:, k:])
    mtar = (~np.isnan(Z[:, k:]))[..., 0].astype(float)
    t_in = in_days / tscale
    t_dec = np.r_[0.0, in_days, out_days] / tscale
    if model is None:
        if cfg["kind"] == "gru":
            model = GRUForecaster(1, hidden, len(out_days), static_dim=0, seed=seed)
        else:
            model = LatentODE(1, latent_dim, hidden, ode_hidden, ode_hidden, encoder=cfg["encoder"],
                              static_dim=0, seed=seed, enc_max_step=7.0 / tscale, dec_max_step=7.5 / tscale)
    params = model.parameters()
    opt = Adam(params, lr=lr, weight_decay=weight_decay)
    xdec = np.concatenate([np.zeros((len(Z), 1, 1)), zin, ztar], 1)
    mdec = np.concatenate([np.zeros((len(Z), 1)), mtr, mtar], 1)
    gn, bad, L = [], 0, np.nan
    for _ in range(niters):
        opt.zero_grad()
        if cfg["kind"] == "gru":
            out = model(zin, mtr, in_days, None)
            d = (out - Tensor(ztar[..., 0])) * Tensor(mtar)
            loss = (d * d).sum() * (1.0 / len(Z))
        else:
            xh, qm, qlv = model.forward(zin, mtr, t_in, t_dec, None, sample=True, t0=0.0)
            loss = gaussian_nll(xh, xdec, mdec, noise_std) + kl_std_normal(qm, qlv)
        L = float(loss.data)
        if not np.isfinite(L):
            bad = 1
            break
        loss.backward()
        g = clip_grad_norm(params, cfg["clip"]) if cfg["clip"] else grad_norm(params)
        gn.append(g)
        if not np.isfinite(g):
            bad = 1
            break
        opt.step()
    diag = dict(final_loss=L, max_gnorm=float(np.max(gn)) if gn else np.nan, diverged=bad)
    return model, scaler, diag


def predict(model, cfg, X, in_days, out_days_pred, scaler, tscale=30.0):
    """X: (m, k_in) log10 CAR-T (NaN = không đo). Trả về (m, len(out_days_pred)).

    GRU có số đầu ra cố định theo lúc huấn luyện: dự báo của nó gán cho out_days_pred theo thứ tự."""
    in_days = np.asarray(in_days, float)
    mu, sd = scaler
    x = np.nan_to_num(((X - mu) / sd))[..., None]
    m = (~np.isnan(X)).astype(float)
    if cfg["kind"] == "gru":
        pz = model(x, m, in_days, None).data
    else:
        t_dec = np.r_[0.0, in_days, np.asarray(out_days_pred, float)] / tscale
        xh, _, _ = model.forward(x, m, in_days / tscale, t_dec, None, sample=False, t0=0.0)
        k_out = len(out_days_pred)
        pz = np.stack([xh[-k_out + j].data[:, 0] for j in range(k_out)], 1)
    return pz * sd + mu
