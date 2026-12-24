"""Học chuyển giao cho mô hình dự báo động học CAR-T -> results/nv8_transfer/

Câu hỏi: bổ sung dữ liệu từ các đoàn hệ ngoài có cải thiện được mô hình Latent ODE-LSTM trên
VinCART hay không.

Thiết kế:
  Lưới thời gian chung      ngày 7 và 14 làm đầu vào, ngày 21 và 28 làm đầu ra. Mỗi đoàn hệ được
                            nội suy tuyến tính trên thang log10 về lưới này, trong phạm vi các
                            mốc đo thực có của đoàn hệ đó.
  Tập tiền huấn luyện       Stanford cộng dCAR-T, thêm bệnh nhân ảo sinh từ mô hình cơ chế
                            Stein 2019 nếu có.
  Tinh chỉnh và đánh giá    VinCART, bỏ một bệnh nhân. Bộ chuẩn hoá được giữ nguyên từ bước tiền
                            huấn luyện để tránh rò rỉ thông tin của bệnh nhân kiểm tra.
  Đối chứng                 cùng kiến trúc nhưng chỉ huấn luyện trên 15 bệnh nhân VinCART, cùng
                            số vòng lặp; và các công thức đơn giản.

Chạy:  python scripts/nv8_transfer_forecast.py
"""
import common  # noqa: F401

import copy

import numpy as np
import pandas as pd
from scipy import stats

from pccrs import dcart
from transfer import forecast as TF
from vincart.config import DATA_DIR, OUT_DIR

out = OUT_DIR / "nv8_transfer"
out.mkdir(parents=True, exist_ok=True)

IN_DAYS = [7.0, 14.0]
OUT_DAYS = [21.0, 28.0]
GRID = IN_DAYS + OUT_DAYS
NITERS_PRE, NITERS_FT = 600, 200
SEEDS = (0, 1, 2)
CONFIGS = ["Latent ODE-LSTM", "Latent ODE-LSTM + GC", "Latent ODE-RNN", "GRU"]
N_VIRTUAL = 200


def interp_patient(days, vals, grid):
    """Nội suy tuyến tính log10 về lưới chung, chỉ trong phạm vi mốc đo thực có."""
    d = np.asarray(days, float)
    v = np.asarray(vals, float)
    ok = np.isfinite(d) & np.isfinite(v)
    d, v = d[ok], v[ok]
    if len(d) < 2:
        return None
    o = np.argsort(d)
    d, v = d[o], v[o]
    if grid[0] < d.min() or grid[-1] > d.max():
        return None
    return np.interp(grid, d, v)


def cohort_matrix(long, grid, id_col="patient_id", day_col="day", val_col="log10_cart"):
    rows, ids = [], []
    for pid, s in long.groupby(id_col):
        r = interp_patient(s[day_col], s[val_col], grid)
        if r is not None:
            rows.append(r)
            ids.append(pid)
    return (np.vstack(rows) if rows else np.empty((0, len(grid)))), ids


print("=" * 78)
print("1. CHUẨN BỊ BA ĐOÀN HỆ TRÊN LƯỚI THỜI GIAN CHUNG")
print("=" * 78)

# --- Stanford -----------------------------------------------------------------
from transfer import stanford as ST

sp, scart, sq, slog = ST.clean(DATA_DIR / "stanford" / "Yescarta-Cohort-Data.csv",
                               DATA_DIR / "stanford" / "Yescarta-Validation-Cohort-Data.csv",
                               DATA_DIR / "stanford" / "Yescarta-qPCR-Results.csv")
Ys, ids_s = cohort_matrix(scart, GRID)
print(f"  Stanford: {len(ids_s)} bệnh nhân dùng được trên lưới {GRID} "
      f"(tổng {scart.patient_id.nunique()} bệnh nhân có số đo)")

# --- dCAR-T -------------------------------------------------------------------
dlong, dlog = dcart.clean(DATA_DIR / "dcart" / "dcart_source_data.xlsx")
Yd, ids_d = cohort_matrix(dlong, GRID)
print(f"  dCAR-T: {len(ids_d)} bệnh nhân dùng được (tổng {dlong.patient_id.nunique()})")

# --- VinCART ------------------------------------------------------------------
vin_long = pd.read_csv(OUT_DIR / "task2" / "cart_cleaned.csv")
vc = vin_long[vin_long.variable == "cart_count_PB"].copy()
pos = vc.loc[vc.value > 0, "value"]
floor = float(pos.min()) / 2
vc["log10_cart"] = np.log10(vc.value.clip(lower=floor))
Yv, ids_v = cohort_matrix(vc, GRID)
print(f"  VinCART: {len(ids_v)} bệnh nhân dùng được (tổng {vc.patient_id.nunique()})")

# --- bệnh nhân ảo từ mô hình cơ chế -------------------------------------------
Yvirt = np.empty((0, len(GRID)))
try:
    from odelstm import kinetics as KIN
    pop = KIN.population(np.array(GRID), np.vstack([Ys, Yd]) if len(Ys) and len(Yd) else
                         (Ys if len(Ys) else Yd))
    rng = np.random.default_rng(0)
    Yvirt, _ = KIN.virtual_patients(pop, np.array(GRID), N_VIRTUAL, rng)
    Yvirt = np.asarray(Yvirt, float)
    Yvirt = Yvirt[np.isfinite(Yvirt).all(axis=1)]
    print(f"  Bệnh nhân ảo sinh từ mô hình Stein 2019: {len(Yvirt)}")
except Exception as e:                                        # pragma: no cover
    print(f"  Không sinh được bệnh nhân ảo: {type(e).__name__}: {e}")

Ypre = np.vstack([a for a in (Ys, Yd, Yvirt) if len(a)])
print(f"\n  Tập tiền huấn luyện: {len(Ypre)} đường cong "
      f"({len(Ys)} Stanford + {len(Yd)} dCAR-T + {len(Yvirt)} ảo)")
pd.DataFrame(dict(doan_he=["Stanford", "dCAR-T", "Bệnh nhân ảo", "VinCART"],
                  n=[len(Ys), len(Yd), len(Yvirt), len(Yv)])).to_csv(
    out / "co_mau_tung_doan_he.csv", index=False, encoding="utf-8-sig")

# ====================================================== 2. bỏ một bệnh nhân VinCART
print()
print("=" * 78)
print("2. BỎ MỘT BỆNH NHÂN TRÊN VinCART: CÓ TIỀN HUẤN LUYỆN SO VỚI KHÔNG")
print("=" * 78)
k = len(IN_DAYS)

# Tiền huấn luyện chỉ dùng dữ liệu ngoài nên không phụ thuộc bệnh nhân VinCART nào được giữ lại.
# Vì vậy mỗi cặp (cấu hình, hạt giống) chỉ cần huấn luyện một lần rồi sao chép để tinh chỉnh.
print("  Tiền huấn luyện trên dữ liệu ngoài:")
PRE = {}
for cname in CONFIGS:
    for seed in SEEDS:
        m_p, sc_p, _ = TF.fit(TF.CONFIGS[cname], Ypre, IN_DAYS, OUT_DAYS, seed=seed,
                              niters=NITERS_PRE)
        PRE[(cname, seed)] = (m_p, sc_p)
    print(f"    {cname} xong")

rows = []
for i, pid in enumerate(ids_v):
    tr = np.delete(np.arange(len(ids_v)), i)
    Ytr_vin = Yv[tr]
    xte, yte = Yv[i, :k], Yv[i, k:]

    for name, pred in TF.baseline_preds(Ytr_vin, xte, IN_DAYS, OUT_DAYS).items():
        for j, d in enumerate(OUT_DAYS):
            rows.append(dict(patient_id=pid, mo_hinh=name, che_do="công thức đơn giản",
                             ngay=d, seed=-1, thuc_te=yte[j], du_bao=pred[j],
                             sai_so=abs(pred[j] - yte[j]) if np.isfinite(pred[j]) else np.nan))

    for cname in CONFIGS:
        cfg = TF.CONFIGS[cname]
        for seed in SEEDS:
            # (a) chỉ VinCART
            m_a, sc_a, _ = TF.fit(cfg, Ytr_vin, IN_DAYS, OUT_DAYS, seed=seed,
                                  niters=NITERS_PRE)
            p_a = TF.predict(m_a, cfg, xte[None, :], IN_DAYS, OUT_DAYS, sc_a)[0]
            # (b) tiền huấn luyện ngoài rồi tinh chỉnh trên VinCART
            m_p, sc_p = PRE[(cname, seed)]
            m_b, sc_b, _ = TF.fit(cfg, Ytr_vin, IN_DAYS, OUT_DAYS, seed=seed,
                                  niters=NITERS_FT, model=copy.deepcopy(m_p), scaler=sc_p)
            p_b = TF.predict(m_b, cfg, xte[None, :], IN_DAYS, OUT_DAYS, sc_b)[0]
            # (c) chỉ tiền huấn luyện, không tinh chỉnh
            p_c = TF.predict(m_p, cfg, xte[None, :], IN_DAYS, OUT_DAYS, sc_p)[0]

            for tag, pp in [("chỉ VinCART", p_a), ("tiền huấn luyện + tinh chỉnh", p_b),
                            ("chỉ dữ liệu ngoài", p_c)]:
                for j, d in enumerate(OUT_DAYS):
                    rows.append(dict(patient_id=pid, mo_hinh=cname, che_do=tag, ngay=d,
                                     seed=seed, thuc_te=yte[j], du_bao=pp[j],
                                     sai_so=abs(pp[j] - yte[j])))
    print(f"  {pid} ({i + 1}/{len(ids_v)}) xong")

pred = pd.DataFrame(rows)
pred.to_csv(out / "du_bao_chuyen_giao.csv", index=False, encoding="utf-8-sig")


def cluster_ci(df, n=4000, seed=0):
    per = df.groupby("patient_id").sai_so.mean().dropna().values
    if not len(per):
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    v = [per[rng.integers(0, len(per), len(per))].mean() for _ in range(n)]
    return float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))


agg = (pred.groupby(["mo_hinh", "che_do", "patient_id"]).sai_so.mean()
       .groupby(["mo_hinh", "che_do"]).agg(["mean", "count"]))
agg.columns = ["mae", "n_benh_nhan"]
cis = [cluster_ci(pred[(pred.mo_hinh == m) & (pred.che_do == c)]) for m, c in agg.index]
agg["ci_lo"], agg["ci_hi"] = zip(*cis)
agg = agg.sort_values("mae")
agg.to_csv(out / "mae_chuyen_giao.csv", encoding="utf-8-sig")
print()
print("  Sai số tuyệt đối trung bình trên thang log10, bootstrap theo cụm bệnh nhân:")
print(agg.to_string(float_format=lambda v: f"{v:.4f}"))

# ================================ 3. kiểm định ghép cặp: tiền huấn luyện có giúp không
print()
print("=" * 78)
print("3. TIỀN HUẤN LUYỆN CÓ LÀM GIẢM SAI SỐ KHÔNG")
print("=" * 78)
per_pat = pred.pivot_table(index="patient_id", columns=["mo_hinh", "che_do"],
                           values="sai_so", aggfunc="mean")
cmp_rows = []
for cname in CONFIGS:
    try:
        a = per_pat[(cname, "chỉ VinCART")].dropna()
        b = per_pat[(cname, "tiền huấn luyện + tinh chỉnh")].dropna()
    except KeyError:
        continue
    idx = a.index.intersection(b.index)
    if len(idx) < 5:
        continue
    w = stats.wilcoxon(a.loc[idx], b.loc[idx])
    cmp_rows.append(dict(mo_hinh=cname, n_cap=len(idx),
                         mae_chi_vincart=float(a.loc[idx].mean()),
                         mae_chuyen_giao=float(b.loc[idx].mean()),
                         chenh_lech=float(b.loc[idx].mean() - a.loc[idx].mean()),
                         p_wilcoxon=float(w.pvalue)))
cmp = pd.DataFrame(cmp_rows)
if len(cmp):
    from vincart.vin_core import holm
    cmp["p_holm"] = holm(cmp["p_wilcoxon"].values)
    cmp["ket_luan"] = np.where(cmp["p_holm"] < 0.05,
                               np.where(cmp["chenh_lech"] < 0, "chuyển giao tốt hơn",
                                        "chuyển giao kém hơn"), "không khác biệt")
cmp.to_csv(out / "kiem_dinh_chuyen_giao.csv", index=False, encoding="utf-8-sig")
print(cmp.to_string(index=False, float_format=lambda v: f"{v:.4f}") if len(cmp) else "  Không đủ cặp.")

# So sánh mô hình tốt nhất của nhóm mạng nơ-ron với công thức đơn giản tốt nhất
simple = agg[agg.index.get_level_values("che_do") == "công thức đơn giản"]
neural = agg[agg.index.get_level_values("che_do") != "công thức đơn giản"]
if len(simple) and len(neural):
    bs, bn = simple.index[0], neural.index[0]
    a = per_pat[bs].dropna()
    b = per_pat[bn].dropna()
    idx = a.index.intersection(b.index)
    w = stats.wilcoxon(a.loc[idx], b.loc[idx])
    print()
    print(f"  Công thức đơn giản tốt nhất: {bs[0]} (MAE {simple.iloc[0]['mae']:.4f})")
    print(f"  Mạng nơ-ron tốt nhất: {bn[0]} / {bn[1]} (MAE {neural.iloc[0]['mae']:.4f})")
    print(f"  Chênh lệch {neural.iloc[0]['mae'] - simple.iloc[0]['mae']:+.4f} log10, "
          f"Wilcoxon p = {w.pvalue:.4f} trên {len(idx)} bệnh nhân")
    pd.DataFrame([dict(cong_thuc_don_gian=bs[0], mae_don_gian=simple.iloc[0]["mae"],
                       mang_no_ron=f"{bn[0]} / {bn[1]}", mae_mang=neural.iloc[0]["mae"],
                       chenh_lech=neural.iloc[0]["mae"] - simple.iloc[0]["mae"],
                       n_benh_nhan=len(idx), p_wilcoxon=float(w.pvalue))]).to_csv(
        out / "mang_so_voi_cong_thuc.csv", index=False, encoding="utf-8-sig")

print("\nĐã ghi xong results/nv8_transfer/")
