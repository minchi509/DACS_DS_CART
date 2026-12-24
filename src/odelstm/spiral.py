"""Thí nghiệm xoắn ốc (spiral) của Chen et al. 2018 / Coelho et al. 2024, cài lại bằng NumPy.

Sinh dữ liệu giống hệt ``generate_spiral2d`` trong mã tác giả (latentODE_*_workingSpiral.py),
nhưng lưu thêm chỉ số bắt đầu của mỗi đoạn để đánh giá định lượng:
- MSE tái tạo: so sánh dự đoán với quỹ đạo thật (không nhiễu) tại các điểm đã thấy;
- MSE ngoại suy: tại ``n_extrap`` điểm kế tiếp (chưa thấy, t > điểm cuối).
"""
from __future__ import annotations

import time

import numpy as np

from .autograd import Adam, clip_grad_norm, grad_norm
from .models import LatentODE, gaussian_nll, kl_std_normal


def generate_spiral2d(rng, nspiral=1000, ntotal=1000, nsample=100, start=0.0, stop=6 * np.pi,
                      noise_std=0.3, a=0.0, b=0.3):
    orig_ts = np.linspace(start, stop, num=ntotal)
    samp_ts = orig_ts[:nsample]
    zs_cw = stop + 1.0 - orig_ts
    rs_cw = a + b * 50.0 / zs_cw
    cw = np.stack((rs_cw * np.cos(zs_cw) - 5.0, rs_cw * np.sin(zs_cw)), axis=1)
    zs_cc = orig_ts
    rw_cc = a + b * zs_cc
    cc = np.stack((rw_cc * np.cos(zs_cc) + 5.0, rw_cc * np.sin(zs_cc)), axis=1)
    orig, samp, t0s, dirs = [], [], [], []
    for _ in range(nspiral):
        t0 = int(np.argmax(rng.multinomial(1, [1.0 / (ntotal - 2.0 * nsample)] * (ntotal - 2 * nsample)))) + nsample
        is_cc = bool(rng.random() > 0.5)
        tr = cc if is_cc else cw
        s = tr[t0:t0 + nsample].copy() + rng.standard_normal((nsample, 2)) * noise_std
        orig.append(tr)
        samp.append(s)
        t0s.append(t0)
        dirs.append(is_cc)
    return np.stack(orig), np.stack(samp), orig_ts, samp_ts, np.array(t0s), np.array(dirs)


def run_spiral(encoder="lstm_author", clip=None, seed=0, niters=750, nspiral=1000, nsample=100,
               n_obs=None, lr=0.01, latent_dim=25, nhidden=20, rnn_nhidden=25, noise_std=0.3,
               author_mode=True, n_extrap=100, log_every=50, verbose=True):
    """author_mode=True: giống mã tác giả (dùng chung f cho mã hóa/giải mã, bước thời gian
    chỉ số t-1 -> t, chuỗi đều 100 điểm). author_mode=False: chuỗi không đều n_obs điểm chọn
    ngẫu nhiên trong đoạn 100 điểm, bộ mã hóa dùng khoảng thời gian thật (như mô tả trong bài báo)."""
    rng = np.random.default_rng(seed)
    orig, samp, orig_ts, samp_ts, t0s, dirs = generate_spiral2d(rng, nspiral=nspiral, nsample=nsample,
                                                               noise_std=noise_std)
    B, T, _ = samp.shape
    if author_mode:
        mask = np.ones((B, T))
        share = True
        enc_h = latent_dim
    else:
        k = n_obs or T
        mask = np.zeros((B, T))
        for i in range(B):
            mask[i, rng.choice(T, size=k, replace=False)] = 1
        share = False
        enc_h = rnn_nhidden
    model = LatentODE(obs_dim=2, latent_dim=latent_dim, enc_hidden=enc_h, ode_hidden=nhidden,
                      dec_hidden=nhidden, encoder=encoder, share_func=share, seed=seed,
                      author_time=author_mode)
    params = model.parameters()
    opt = Adam(params, lr=lr)
    hist = []
    t_start = time.time()
    avg = None
    for it in range(1, niters + 1):
        opt.zero_grad()
        xh, mu, lv = model.forward(samp, mask, samp_ts, samp_ts, sample=True)
        nll = gaussian_nll(xh, samp, mask, noise_std)
        kl = kl_std_normal(mu, lv)
        loss = nll + kl
        L = float(loss.data)
        if not np.isfinite(L):
            hist.append(dict(it=it, loss=L, gnorm=np.nan, clipped=0))
            if verbose:
                print(f"[{encoder} clip={clip} seed={seed}] it {it}: loss không hữu hạn -> dừng")
            break
        loss.backward()
        g = clip_grad_norm(params, clip) if clip else grad_norm(params)
        if not np.isfinite(g):
            hist.append(dict(it=it, loss=L, gnorm=g, clipped=0))
            break
        opt.step()
        avg = L if avg is None else 0.99 * avg + 0.01 * L
        hist.append(dict(it=it, loss=L, avg_elbo=-avg, gnorm=g, clipped=int(bool(clip) and g > clip)))
        if verbose and (it % log_every == 0 or it == 1):
            print(f"[{encoder} clip={clip} seed={seed}] it {it}: loss {L:.2f}, chuẩn gradient {g:.2f}, "
                  f"{time.time()-t_start:.0f}s", flush=True)
    # ------------- đánh giá trên chính các chuỗi (như tác giả) và ngoại suy
    xh, mu, lv = model.forward(samp, mask, samp_ts, samp_ts, sample=False)
    pred = np.stack([x.data for x in xh], 1)
    idx = t0s[:, None] + np.arange(T)[None]
    truth = np.take_along_axis(orig, idx[..., None].repeat(2, -1), 1)
    rec_mse = float(((pred - truth) ** 2).mean())
    rec_mse_obs = float((((pred - samp) ** 2).sum(-1) * mask).sum() / mask.sum() / 2)
    dt = samp_ts[1] - samp_ts[0]
    ext_ts = np.r_[samp_ts, samp_ts[-1] + dt * np.arange(1, n_extrap + 1)]
    z0 = mu
    xe = model.decode(z0, ext_ts)
    pe = np.stack([x.data for x in xe[T:]], 1)
    idx_e = t0s[:, None] + T + np.arange(n_extrap)[None]
    idx_e = np.minimum(idx_e, orig.shape[1] - 1)
    te = np.take_along_axis(orig, idx_e[..., None].repeat(2, -1), 1)
    ext_mse = float(((pe - te) ** 2).mean())
    return dict(encoder=encoder, clip=clip or 0, seed=seed, niters=len(hist), author_mode=author_mode,
                n_obs=int(mask.sum(1).mean()), final_loss=hist[-1]["loss"],
                rec_mse_truth=rec_mse, rec_mse_noisy=rec_mse_obs, extrap_mse=ext_mse,
                max_gnorm=float(np.nanmax([h["gnorm"] for h in hist])),
                frac_clipped=float(np.mean([h["clipped"] for h in hist])),
                diverged=int(not np.isfinite(hist[-1]["loss"]) or not np.isfinite(hist[-1]["gnorm"])),
                seconds=time.time() - t_start), hist, dict(pred=pred[:4], truth=truth[:4], samp=samp[:4],
                                                          mask=mask[:4], ext=pe[:4], ext_truth=te[:4],
                                                          orig=orig[:4], t0=t0s[:4], dirs=dirs[:4])
