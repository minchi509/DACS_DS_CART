"""Kiểm định ngoài cho bài toán dự báo động học CAR-T -> results/nv7_forecast/

Bài toán: từ số đo ở hai mốc sớm, dự báo số đo ở hai mốc muộn.
Tập kiểm định ngoài: 31 bệnh nhân u lympho tế bào B của thử nghiệm dCAR-T, dữ liệu công bố
kèm bài báo. Dữ liệu gốc gộp theo khoảng ngày nên mỗi khoảng quy về điểm giữa.

Mục tiêu: kiểm tra trên một đoàn hệ độc lập thứ tự xếp hạng giữa các mô hình mà đồ án đã
quan sát trên VinCART, trong đó công thức tỉ lệ trung bình vượt các mô hình Latent ODE khi
chuỗi đầu vào chỉ có hai mốc.

Chạy:  python scripts/nv7_forecast_external.py
"""
import common  # noqa: F401

import numpy as np
import pandas as pd
from scipy import stats

from pccrs import dcart
from transfer import forecast as TF
from vincart.config import DATA_DIR, OUT_DIR

out = OUT_DIR / "nv7_forecast"
out.mkdir(parents=True, exist_ok=True)

IN_DAYS = [3.0, 8.0]
OUT_DAYS = [15.5, 30.5]
NITERS = 400
SEEDS = (0, 1, 2)
CONFIGS = ["Latent ODE-RNN", "Latent ODE-LSTM", "Latent ODE-LSTM + GC", "GRU"]

print("=" * 78)
print("1. ĐỌC DỮ LIỆU dCAR-T")
print("=" * 78)
long, log = dcart.clean(DATA_DIR / "dcart" / "dcart_source_data.xlsx")
long.to_csv(out / "dcart_long.csv", index=False, encoding="utf-8-sig")
log.to_csv(out / "dcart_cleaning_log.csv", index=False, encoding="utf-8-sig")
for _, r in log.iterrows():
    print(f"  [{r['muc']}] {r['chi_tiet']}")

Y, ids = dcart.matrix(long, IN_DAYS, OUT_DAYS)
print(f"\n  Ma trận dùng được: {Y.shape[0]} bệnh nhân x {Y.shape[1]} mốc "
      f"(đầu vào ngày {IN_DAYS}, đầu ra ngày {OUT_DAYS})")
print(f"  Số bệnh nhân bị loại vì thiếu mốc: {long.patient_id.nunique() - Y.shape[0]}")

# ================================================== 2. dự báo bỏ một bệnh nhân
print()
print("=" * 78)
print("2. DỰ BÁO BỎ MỘT BỆNH NHÂN TRÊN TẬP NGOÀI")
print("=" * 78)
k = len(IN_DAYS)
rows = []
for i, pid in enumerate(ids):
    tr = np.delete(np.arange(len(ids)), i)
    Ytr = Y[tr]
    xte, yte = Y[i, :k], Y[i, k:]

    for name, pred in TF.baseline_preds(Ytr, xte, IN_DAYS, OUT_DAYS).items():
        for j, d in enumerate(OUT_DAYS):
            rows.append(dict(patient_id=pid, mo_hinh=name, ngay=d, seed=-1,
                             thuc_te=yte[j], du_bao=pred[j],
                             sai_so=abs(pred[j] - yte[j]) if np.isfinite(pred[j]) else np.nan))

    for cname in CONFIGS:
        cfg = TF.CONFIGS[cname]
        for seed in SEEDS:
            mdl, sc, _ = TF.fit(cfg, Ytr, IN_DAYS, OUT_DAYS, seed=seed, niters=NITERS)
            p = TF.predict(mdl, cfg, xte[None, :], IN_DAYS, OUT_DAYS, sc)[0]
            for j, d in enumerate(OUT_DAYS):
                rows.append(dict(patient_id=pid, mo_hinh=cname, ngay=d, seed=seed,
                                 thuc_te=yte[j], du_bao=p[j], sai_so=abs(p[j] - yte[j])))
    print(f"  {pid} ({i + 1}/{len(ids)}) xong")

pred = pd.DataFrame(rows)
pred.to_csv(out / "du_bao_dcart.csv", index=False, encoding="utf-8-sig")

# ------------------------------------------------------------------ bảng sai số
agg = (pred.groupby(["mo_hinh", "patient_id"]).sai_so.mean()
       .groupby("mo_hinh").agg(["mean", "std", "count"]))
agg.columns = ["mae", "sd", "n_benh_nhan"]


def cluster_boot_ci(df, model, n=4000, seed=0):
    per = df[df.mo_hinh == model].groupby("patient_id").sai_so.mean().dropna().values
    if not len(per):
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    vals = [per[rng.integers(0, len(per), len(per))].mean() for _ in range(n)]
    return float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))


agg["ci_lo"], agg["ci_hi"] = zip(*[cluster_boot_ci(pred, m) for m in agg.index])
agg = agg.sort_values("mae")
agg.to_csv(out / "mae_dcart.csv", encoding="utf-8-sig")
print()
print("  Sai số tuyệt đối trung bình trên thang log10, bootstrap theo cụm bệnh nhân:")
print(agg.to_string(float_format=lambda v: f"{v:.4f}"))

# -------------------------------------------- so sánh ghép cặp với mô hình tốt nhất
best = agg.index[0]
per_pat = pred.pivot_table(index="patient_id", columns="mo_hinh", values="sai_so", aggfunc="mean")
cmp_rows = []
for m in agg.index:
    if m == best:
        continue
    a, b = per_pat[best].dropna(), per_pat[m].dropna()
    common = a.index.intersection(b.index)
    if len(common) < 5:
        continue
    w = stats.wilcoxon(per_pat.loc[common, best], per_pat.loc[common, m])
    cmp_rows.append(dict(mo_hinh_tot_nhat=best, mo_hinh_so_sanh=m, n_cap=len(common),
                         chenh_lech=float(per_pat.loc[common, m].mean()
                                          - per_pat.loc[common, best].mean()),
                         p_wilcoxon=float(w.pvalue)))
cmp = pd.DataFrame(cmp_rows)
if len(cmp):
    from vincart.vin_core import holm
    cmp["p_holm"] = holm(cmp["p_wilcoxon"].values)
cmp.to_csv(out / "so_sanh_ghep_cap.csv", index=False, encoding="utf-8-sig")
print()
print(f"  So sánh ghép cặp với {best}, có hiệu chỉnh Holm:")
if len(cmp):
    print(cmp.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

# ================================= 3. đối chiếu thứ hạng với kết quả trên VinCART
print()
print("=" * 78)
print("3. ĐỐI CHIẾU THỨ HẠNG VỚI KẾT QUẢ TRÊN VinCART")
print("=" * 78)
vin_path = OUT_DIR / "forecast_bench" / "mae_vin_only.csv"
if vin_path.exists():
    vin = pd.read_csv(vin_path)
    col_m = "mo_hinh" if "mo_hinh" in vin.columns else vin.columns[0]
    col_e = [c for c in vin.columns if "mae" in c.lower()][0]
    vin = vin[[col_m, col_e]].rename(columns={col_m: "mo_hinh", col_e: "mae_vincart"})
    j = agg.reset_index()[["mo_hinh", "mae"]].rename(columns={"mae": "mae_dcart"}).merge(
        vin, on="mo_hinh", how="inner")
    if len(j) >= 3:
        rho = stats.spearmanr(j.mae_dcart, j.mae_vincart)
        j["hang_dcart"] = j.mae_dcart.rank()
        j["hang_vincart"] = j.mae_vincart.rank()
        j.to_csv(out / "doi_chieu_thu_hang.csv", index=False, encoding="utf-8-sig")
        print(j.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        print(f"\n  Tương quan hạng Spearman giữa hai đoàn hệ: rho = {rho.statistic:.3f}, "
              f"p = {rho.pvalue:.3f} trên {len(j)} mô hình chung")
    else:
        print("  Không đủ mô hình trùng tên giữa hai bảng để đối chiếu thứ hạng.")
else:
    print(f"  Chưa có {vin_path}; chạy scripts/forecast_bench_run.py trước.")

print("\nĐã ghi xong results/nv7_forecast/")
