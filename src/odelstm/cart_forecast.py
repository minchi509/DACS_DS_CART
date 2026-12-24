"""Latent ODE-LSTM - Dự báo số lượng CAR-T máu ngoại vi ngày 60 và 90 từ lịch sử đến ngày 30.

Thiết kế đánh giá (chống rò rỉ tương lai)
-----------------------------------------
- Leave-One-Patient-Out (LOPO): 16 vòng, mỗi vòng giữ kín 1 bệnh nhân.
- Bệnh nhân kiểm tra: mô hình CHỈ thấy các lần đo ngày 3, 7, 10, 14, 21, 30.
  Giá trị ngày 60/90 của bệnh nhân này không bao giờ tham gia huấn luyện hay chuẩn hóa.
- Chuẩn hóa (trung bình, độ lệch chuẩn) tính trên 15 bệnh nhân huấn luyện của vòng đó.
- Thang đo: y = log10(CAR-T tế bào/µL). Sai số: MAE trên thang log10.

Mô hình so sánh
---------------
LOCF (giữ giá trị ngày 30), tỉ lệ trung bình (D30 + mức giảm log trung bình của tập huấn
luyện), ngoại suy tuyến tính log D14-D30, GRU (có Δt), Latent ODE-RNN, Latent ODE-LSTM;
biến thể: + gradient clipping (GC), + thông tin nền (diagnosis, liều, %CAR+, tuổi) đưa vào
bước suy ra trạng thái ẩn ban đầu q(z0 | x, s).
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .autograd import Adam, Tensor, clip_grad_norm, grad_norm
from .models import GRUForecaster, LatentODE, gaussian_nll, kl_std_normal

IN_DAYS = np.array([3.0, 7.0, 10.0, 14.0, 21.0, 30.0])
OUT_DAYS = np.array([60.0, 90.0])
ALL_DAYS = np.r_[IN_DAYS, OUT_DAYS, 180.0]     # D180 chỉ dùng để ước lượng mô hình động học
TSCALE = 30.0
STATIC_COLS = ["diag_ALL", "dose", "car_pct", "age"]
STATIC_IL6 = STATIC_COLS + ["log_il6_pre", "log_il6_peak"]
BCELL_FLOOR = 0.025          # 0 (không phát hiện) -> nửa giá trị dương nhỏ nhất (0,05 tế bào/µL)


def _read_long_csv(path):
    """Đọc file dạng dài đã làm sạch, nhận được 2 định dạng:
    - định dạng của dự án (results/task2/cart_cleaned.csv): cột patient_id, variable, day, day_source, value
    - định dạng bản làm sạch độc lập: cột patient, variable, specimen, timepoint, day, day_lo, value
      (dòng 'Day 3/4' có day trống -> lấy day_lo = 3)."""
    df = pd.read_csv(path)
    if "patient_id" in df.columns and "day_source" in df.columns:
        out = df[df.day_source == "nominal"][["patient_id", "variable", "day", "value"]].copy()
        out["variable"] = out.variable.map({"cart_count_PB": "cart", "bcell_count_PB": "bcell"})
        fmt = "của dự án (results/task2/cart_cleaned.csv)"
    elif {"patient", "specimen", "timepoint"} <= set(df.columns):
        d = df[df.specimen == "PB"].copy()
        d["day"] = d["day"].fillna(d["day_lo"])            # 'Day 3/4' -> 3
        d = d[d.timepoint.str.startswith("Day")]
        d["variable"] = d.variable.map({"CAR_T_abs": "cart", "B_cell_abs": "bcell"})
        out = d.rename(columns={"patient": "patient_id"})[["patient_id", "variable", "day", "value"]]
        fmt = "bản làm sạch độc lập (patient/specimen/timepoint)"
    else:
        raise ValueError(f"Không nhận ra định dạng file {path}")
    out = out.dropna(subset=["variable", "day", "value"])
    return out, fmt


def build_dataset(input_csv, patients_csv):
    """Trả về ids, Y (n, 9, 2): kênh 0 = log10 CAR-T, kênh 1 = log10 tế bào B (máu ngoại vi),
    tại các ngày ALL_DAYS; và S (biến nền) đọc từ cart_patients.csv."""
    L, fmt = _read_long_csv(input_csv)
    P = pd.read_csv(patients_csv, index_col=0)
    ids = list(P.index)
    Y = np.full((len(ids), len(ALL_DAYS), 2), np.nan)
    for i, p in enumerate(ids):
        for c, var in enumerate(("cart", "bcell")):
            s = L[(L.patient_id == p) & (L.variable == var)].set_index("day")["value"]
            for j, d in enumerate(ALL_DAYS):
                if d in s.index:
                    v = float(s[d])
                    Y[i, j, c] = np.log10(max(v, 1e-3)) if c == 0 else np.log10(max(v, BCELL_FLOOR))
    il6_pre = P.il6_pre.where(P.il6_pre_censored == 0, P.il6_pre / 2)
    S = pd.DataFrame({"diag_ALL": (P.diagnosis == "ALL").astype(float), "dose": P.dose_excel,
                      "car_pct": P.car_pct, "age": P.age.astype(float),
                      "log_il6_pre": np.log10(il6_pre), "log_il6_peak": np.log10(P.il6_peak)},
                     index=P.index)
    return ids, Y, S, fmt


# ------------------------------------------------------------------ mô hình đơn giản
def baseline_preds(Ytr, xte):
    """Ytr: (n, 8) log10 CAR-T huấn luyện; xte: (6,) đầu vào của BN kiểm tra (có thể có NaN)."""
    last_idx = np.where(~np.isnan(xte))[0][-1]
    last, t_last = xte[last_idx], IN_DAYS[last_idx]
    locf = np.array([last, last])
    # mức thay đổi trung bình (log) từ ngày cuối quan sát đến D60/D90 trên tập huấn luyện
    delta = np.nanmean(Ytr[:, 6:8] - Ytr[:, [last_idx]], axis=0)
    ratio = last + delta
    # ngoại suy tuyến tính theo log từ 2 điểm cuối có quan sát (thường D21, D30)
    obs = np.where(~np.isnan(xte))[0]
    a, b = obs[-2], obs[-1]
    slope = (xte[b] - xte[a]) / (IN_DAYS[b] - IN_DAYS[a])
    lin = xte[b] + slope * (OUT_DAYS - IN_DAYS[b])
    popmean = np.nanmean(Ytr[:, 6:8], axis=0)
    return {"LOCF (giữ D30)": locf, "Tỉ lệ trung bình": ratio, "Ngoại suy log-tuyến tính": lin,
            "Trung bình quần thể": popmean}


# ------------------------------------------------------------------ mô hình nơ-ron
CONFIGS = {
    "GRU": dict(kind="gru", static=False, clip=None),
    "GRU + nền": dict(kind="gru", static=True, clip=None),
    "Latent ODE-RNN": dict(kind="latent", encoder="rnn", static=False, clip=None),
    "Latent ODE-RNN + GC": dict(kind="latent", encoder="rnn", static=False, clip=30.0),
    "Latent ODE-LSTM": dict(kind="latent", encoder="lstm", static=False, clip=None),
    "Latent ODE-LSTM + GC": dict(kind="latent", encoder="lstm", static=False, clip=30.0),
    "Latent ODE-LSTM + nền": dict(kind="latent", encoder="lstm", static=True, clip=None),
    "Latent ODE-LSTM + nền + GC": dict(kind="latent", encoder="lstm", static=True, clip=30.0),
    # ---- phần mở rộng: IL-6, kênh tế bào B, bệnh nhân ảo
    "Latent ODE-LSTM + nền IL-6": dict(kind="latent", encoder="lstm", static="il6", clip=None),
    "Latent ODE-LSTM + kênh tế bào B": dict(kind="latent", encoder="lstm", static=False, clip=None,
                                            channels=2),
    "Latent ODE-LSTM + BN ảo": dict(kind="latent", encoder="lstm", static=False, clip=None, virtual=300),
    "Latent ODE-LSTM + BN ảo + GC": dict(kind="latent", encoder="lstm", static=False, clip=30.0,
                                         virtual=300),
}
EXTENSION = ["Latent ODE-LSTM", "Latent ODE-LSTM + nền IL-6", "Latent ODE-LSTM + kênh tế bào B",
             "Latent ODE-LSTM + BN ảo", "Latent ODE-LSTM + BN ảo + GC"]


def _standardize(Ytr, Str):
    """Ytr: (n, 8, D). Chuẩn hóa từng kênh bằng trung bình/độ lệch chuẩn của tập huấn luyện."""
    D = Ytr.shape[2]
    mu = np.array([np.nanmean(Ytr[..., c]) for c in range(D)])
    sd = np.array([np.nanstd(Ytr[..., c]) for c in range(D)])
    smu, ssd = Str.mean(0), Str.std(0) + 1e-8
    smu[0], ssd[0] = 0.0, 1.0          # biến nhị phân chẩn đoán giữ nguyên 0/1
    return mu, sd, smu, ssd


def train_predict(cfg, Ytr, Str, xte, ste, seed=0, niters=400, lr=0.01, input_dropout=0.0,
                  noise_std=0.25, latent_dim=4, hidden=8, ode_hidden=16, weight_decay=1e-4,
                  n_real=None):
    """Huấn luyện 1 mô hình, dự đoán log10 CAR-T D60, D90 cho BN kiểm tra.

    Ytr: (n, 8, D) huấn luyện (có thể gồm BN ảo ở cuối); xte: (6, D) đầu vào BN kiểm tra.
    Kênh 0 luôn là CAR-T. Chuẩn hóa chỉ dùng n_real BN thật đầu tiên."""
    rng = np.random.default_rng(seed + 999)
    n_real = len(Ytr) if n_real is None else n_real
    D = Ytr.shape[2]
    mu, sd, smu, ssd = _standardize(Ytr[:n_real], Str[:n_real])
    Z = (Ytr - mu) / sd
    zin = Z[:, :6]
    mtr = (~np.isnan(zin[..., 0])).astype(float)
    mtr_c = (~np.isnan(zin)).astype(float)              # mặt nạ từng kênh
    zin = np.nan_to_num(zin)
    ztar = np.nan_to_num(Z[:, 6:8])
    mtar_c = (~np.isnan(Z[:, 6:8])).astype(float)
    mtar = mtar_c[..., 0]
    Sz = (Str - smu) / ssd
    x_te = np.nan_to_num((xte - mu) / sd)[None]
    m_te = (~np.isnan(xte[:, 0])).astype(float)[None]
    s_te = ((ste - smu) / ssd)[None]
    t_in = IN_DAYS / TSCALE
    t_dec = np.r_[0.0, IN_DAYS, OUT_DAYS] / TSCALE
    stat_dim = Str.shape[1] if cfg["static"] else 0
    if cfg["kind"] == "gru":
        model = GRUForecaster(D, hidden, 2, static_dim=stat_dim, seed=seed)
    else:
        model = LatentODE(D, latent_dim, hidden, ode_hidden, ode_hidden, encoder=cfg["encoder"],
                          static_dim=stat_dim, seed=seed, enc_max_step=7.0 / TSCALE,
                          dec_max_step=7.5 / TSCALE)
    params = model.parameters()
    opt = Adam(params, lr=lr, weight_decay=weight_decay)
    gn, clipped, bad = [], 0, 0
    # dữ liệu giải mã: điểm 0 (không quan sát), 6 điểm vào, 2 điểm đích
    xdec = np.concatenate([np.zeros((len(Z), 1, D)), zin, ztar], 1)
    if D == 1:
        mdec = np.concatenate([np.zeros((len(Z), 1)), mtr, mtar], 1)
    for it in range(niters):
        m_in = mtr.copy()
        if input_dropout > 0:                  # mô phỏng thiếu dữ liệu khi huấn luyện
            drop = rng.uniform(size=m_in.shape) < input_dropout
            drop[:, -1] = False                # luôn giữ D30 (điểm cuối của lịch sử)
            m_in = m_in * (~drop)
        opt.zero_grad()
        if cfg["kind"] == "gru":
            out = model(zin, m_in, IN_DAYS, Sz if stat_dim else None)
            d = (out - Tensor(ztar[..., 0])) * Tensor(mtar)
            loss = (d * d).sum() * (1.0 / len(Z))
        else:
            xh, qm, qlv = model.forward(zin, m_in, t_in, t_dec, Sz if stat_dim else None,
                                        sample=True, t0=0.0)
            if D == 1:
                md = mdec.copy()
                md[:, 1:7] = m_in              # chỉ tái tạo các điểm đầu vào thực sự thấy
                loss = gaussian_nll(xh, xdec, md, noise_std) + kl_std_normal(qm, qlv)
            else:                              # nhiều kênh: mặt nạ riêng cho từng kênh
                loss = kl_std_normal(qm, qlv)
                mc = np.concatenate([np.zeros((len(Z), 1, D)), mtr_c * m_in[..., None], mtar_c], 1)
                for c in range(D):
                    xh_c = [x[:, c:c + 1] for x in xh]
                    loss = loss + gaussian_nll(xh_c, xdec[..., c:c + 1], mc[..., c], noise_std)
        L = float(loss.data)
        if not np.isfinite(L):
            bad += 1
            break
        loss.backward()
        g = clip_grad_norm(params, cfg["clip"]) if cfg["clip"] else grad_norm(params)
        gn.append(g)
        clipped += int(bool(cfg["clip"]) and g > cfg["clip"])
        if not np.isfinite(g):
            bad += 1
            break
        opt.step()
    if cfg["kind"] == "gru":
        pz = model(x_te, m_te, IN_DAYS, s_te if stat_dim else None).data[0]
    else:
        xh, qm, qlv = model.forward(x_te, m_te, t_in, t_dec, s_te if stat_dim else None,
                                    sample=False, t0=0.0)
        pz = np.array([xh[-2].data[0, 0], xh[-1].data[0, 0]])
    pred = pz * sd[0] + mu[0]
    diag = dict(final_loss=L, max_gnorm=float(np.max(gn)) if gn else np.nan,
                med_gnorm=float(np.median(gn)) if gn else np.nan,
                frac_clipped=clipped / max(1, len(gn)), diverged=bad)
    if bad or not np.all(np.isfinite(pred)):
        pred = np.array([np.nan, np.nan])
    return pred, diag


def lopo(input_csv, patients_csv, configs=None, seeds=(0,), niters=400, drop_test=None,
         input_dropout=0.0, verbose=True, rng_drop=0, mechanistic=True):
    """Chạy LOPO cho mọi cấu hình, đọc dữ liệu từ file CSV đã làm sạch.

    drop_test: số điểm đầu vào bị xóa ngẫu nhiên ở BN kiểm tra (luôn giữ D30)."""
    from . import kinetics
    ids, Yall, Sdf, fmt = build_dataset(input_csv, patients_csv)
    if verbose:
        print(f"Đầu vào: {input_csv} (định dạng {fmt}); {len(ids)} BN; "
              f"thiếu CAR-T D3-D90: {int(np.isnan(Yall[:, :8, 0]).sum())} ô", flush=True)
    Y = Yall[:, :8]                       # D3..D90
    configs = list(CONFIGS) if configs is None else configs
    rows, kin_rows = [], []
    rdrop = np.random.default_rng(rng_drop)
    drops = {}
    for i, p in enumerate(ids):
        x = Y[i, :6].copy()
        if drop_test:
            k = rdrop.choice(5, size=drop_test, replace=False)   # chỉ xóa trong D3..D21
            x[k] = np.nan
            drops[p] = [int(IN_DAYS[j]) for j in k]
        tr = np.arange(len(ids)) != i
        truth = Y[i, 6:8, 0]
        for name, pr in baseline_preds(Y[tr, :, 0], x[:, 0]).items():
            rows.append(dict(patient_id=p, model=name, seed="-", pred60=pr[0], pred90=pr[1],
                             true60=truth[0], true90=truth[1]))
        # mô hình động học Stein 2019: quần thể ước lượng trên 15 BN huấn luyện của vòng này
        need_pop = mechanistic or any(CONFIGS[c].get("virtual") for c in configs)
        pop = kinetics.population(ALL_DAYS, Yall[tr, :, 0]) if need_pop else None
        if mechanistic:
            ok = ~np.isnan(x[:, 0])
            pr, th = kinetics.predict_map(pop, IN_DAYS[ok], x[ok, 0], OUT_DAYS)
            rows.append(dict(patient_id=p, model="Mô hình động học (Stein 2019)", seed="-",
                             pred60=pr[0], pred90=pr[1], true60=truth[0], true90=truth[1]))
            kin_rows.append(dict(patient_id=p, **dict(zip(kinetics.NAMES, th)), sigma_pop=pop["sigma"]))
        for name in configs:
            cfg = CONFIGS[name]
            D = cfg.get("channels", 1)
            cols = STATIC_IL6 if cfg["static"] == "il6" else STATIC_COLS
            S = Sdf[cols].values.astype(float)
            Ytr, Str = Y[tr, :, :D], S[tr]
            for sd in seeds:
                if cfg.get("virtual"):
                    rv = np.random.default_rng(1000 * sd + i)
                    Yv, _ = kinetics.virtual_patients(pop, np.r_[IN_DAYS, OUT_DAYS], cfg["virtual"], rv)
                    Ytrain = np.concatenate([Ytr, Yv[..., None]], 0)
                    Strain = np.concatenate([Str, np.repeat(Str.mean(0, keepdims=True), len(Yv), 0)], 0)
                else:
                    Ytrain, Strain = Ytr, Str
                t0 = time.time()
                pr, dg = train_predict(cfg, Ytrain, Strain, x[:, :D], S[i], seed=sd, niters=niters,
                                       input_dropout=input_dropout, n_real=len(Ytr))
                rows.append(dict(patient_id=p, model=name, seed=sd, pred60=pr[0], pred90=pr[1],
                                 true60=truth[0], true90=truth[1], sec=time.time() - t0, **dg))
        if verbose:
            print(f"  xong BN {p} ({i+1}/{len(ids)})", flush=True)
    df = pd.DataFrame(rows)
    df["ae60"] = (df.pred60 - df.true60).abs()
    df["ae90"] = (df.pred90 - df.true90).abs()
    df["ae"] = (df.ae60 + df.ae90) / 2
    return df, drops, pd.DataFrame(kin_rows)


def summarize(df):
    """MAE theo mô hình: trung bình trên BN cho từng seed, rồi trung bình ± SD qua các seed."""
    per_seed = df.groupby(["model", "seed"]).agg(mae60=("ae60", "mean"), mae90=("ae90", "mean"),
                                                 mae=("ae", "mean"), n_fail=("pred60", lambda s: s.isna().sum()))
    out = per_seed.groupby("model").agg(mae60=("mae60", "mean"), mae60_sd=("mae60", "std"),
                                        mae90=("mae90", "mean"), mae90_sd=("mae90", "std"),
                                        mae=("mae", "mean"), mae_sd=("mae", "std"),
                                        n_seeds=("mae", "size"), n_fail=("n_fail", "sum"))
    if "max_gnorm" in df:
        st = df.groupby("model").agg(max_gnorm=("max_gnorm", "max"), med_gnorm=("med_gnorm", "median"),
                                     frac_clipped=("frac_clipped", "mean"), diverged=("diverged", "sum"))
        out = out.join(st)
    return out.sort_values("mae")
