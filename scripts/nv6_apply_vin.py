"""Áp mô hình học từ pcCRS sang 16 bệnh nhân VinCART -> results/nv6_vin/

Thiết kế: mô hình chỉ dùng nhóm đặc trưng lâm sàng, tức những biến VinCART cũng có. Mô hình
được huấn luyện hoàn toàn trên pcCRS, không có dòng nào của VinCART tham gia huấn luyện.

Ba nội dung:
  1. Nguy cơ dự đoán cho từng bệnh nhân VinCART (chỉ lưu ở file riêng tư).
  2. Tỉ lệ số ca quan sát trên số ca kỳ vọng, kèm khoảng tin cậy Poisson chính xác.
  3. Khả năng phân biệt trên nhãn CRS bất kỳ của VinCART, kèm kiểm định hoán vị.

Chạy:  python scripts/nv6_apply_vin.py
"""
import common  # noqa: F401

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

from dataqual import harmonise
from pccrs import features as F
from pccrs import model as M
from vincart.config import OUT_DIR

out = OUT_DIR / "nv6_vin"
out.mkdir(parents=True, exist_ok=True)
nv2 = OUT_DIR / "nv2"

pat = pd.read_csv(nv2 / "pccrs_patients.csv", index_col=0)
daily = pd.read_csv(nv2 / "pccrs_daily.csv")
vin_pat = pd.read_csv(OUT_DIR / "task2" / "cart_patients.csv", index_col=0)
vin_map = harmonise.vin_to_pccrs(vin_pat)

print("=" * 78)
print("1. HUẤN LUYỆN TRÊN pcCRS VỚI NHÓM ĐẶC TRƯNG LÂM SÀNG")
print("=" * 78)
results = []
for thr in (2, 3):
    X_all, y, info = F.build(pat, daily, last_day=0, thr=thr)
    Xc = F.clinical_only(X_all)
    cols = list(Xc.columns)
    print(f"  CRS >= {thr}: n = {info['n']}, số biến cố = {info['n_event']}, "
          f"biến dùng = {cols}")

    # chọn mô hình theo kiểm định chéo trên pcCRS, không nhìn vào VinCART
    scores = {name: M.cv_scores(m, Xc, y, seed=0)[0] for name, m in M.models(0).items()}
    best_name = max(scores, key=scores.get)
    print(f"    Mô hình chọn theo kiểm định chéo: {best_name} (AUC = {scores[best_name]:.3f})")
    fitted = M.models(0)[best_name].fit(Xc, y)

    Xv = vin_map.reindex(columns=cols)
    n_na = int(Xv.isna().sum().sum())
    pv = fitted.predict_proba(Xv.fillna(Xc.median()))[:, 1]
    print(f"    Áp sang VinCART: {len(Xv)} bệnh nhân, {n_na} ô thiếu được điền bằng trung vị "
          f"của tập huấn luyện")

    vin_out = pd.DataFrame({"nguy_co_du_doan": pv}, index=vin_map.index)
    vin_out["chan_doan"] = vin_map["diagnosis"].values
    vin_out[f"crs_ge{thr}_thuc_te"] = vin_map[f"crs_ge{thr}"].values
    vin_out["crs_any_thuc_te"] = vin_map["crs_any"].values
    vin_out.to_csv(out / f"nguy_co_vincart_ge{thr}_PRIVATE.csv", encoding="utf-8-sig")

    obs = int(pd.to_numeric(vin_map[f"crs_ge{thr}"], errors="coerce").sum())
    exp = float(np.sum(pv))
    lo_o, hi_o = (stats.chi2.ppf(0.025, 2 * obs) / 2 if obs else 0.0,
                  stats.chi2.ppf(0.975, 2 * (obs + 1)) / 2)
    oe = obs / exp if exp > 0 else np.nan
    print(f"    Quan sát {obs} ca, kỳ vọng {exp:.2f} ca, tỉ lệ O/E = {oe:.2f} "
          f"(khoảng tin cậy Poisson chính xác của số quan sát: {lo_o:.2f} đến {hi_o:.2f})")

    auc_any = np.nan
    p_perm = np.nan
    yv = pd.to_numeric(vin_map["crs_any"], errors="coerce").values.astype(int)
    if len(np.unique(yv)) == 2:
        auc_any = roc_auc_score(yv, pv)
        rng = np.random.default_rng(0)
        cnt = sum(roc_auc_score(rng.permutation(yv), pv) >= auc_any for _ in range(1000))
        p_perm = (cnt + 1) / 1001
        print(f"    Khả năng phân biệt trên nhãn CRS bất kỳ của VinCART: AUC = {auc_any:.3f}, "
              f"p hoán vị = {p_perm:.3f}")

    results.append(dict(nhan=f"CRS >= {thr}", mo_hinh=best_name,
                        auc_cv_pccrs=scores[best_name], n_pccrs=info["n"],
                        n_bien_co_pccrs=info["n_event"], n_vincart=len(Xv),
                        quan_sat=obs, ky_vong=exp, o_tren_e=oe,
                        ci_quan_sat_lo=lo_o, ci_quan_sat_hi=hi_o,
                        auc_vincart_crs_any=auc_any, p_hoan_vi=p_perm,
                        nguy_co_trung_binh=float(np.mean(pv)),
                        nguy_co_nho_nhat=float(np.min(pv)), nguy_co_lon_nhat=float(np.max(pv))))

res = pd.DataFrame(results)
res.to_csv(out / "ket_qua_ap_mo_hinh.csv", index=False, encoding="utf-8-sig")

print()
print("=" * 78)
print("2. CÔNG SUẤT THỐNG KÊ CỦA PHÉP KIỂM TRA TRÊN 16 BỆNH NHÂN")
print("=" * 78)
from vincart.vin_core import power_auc

pw = []
ti_le_duong = float(pd.to_numeric(vin_map["crs_any"], errors="coerce").mean())
for n in (16, 30, 50, 100, 150):
    n_pos = max(int(round(n * ti_le_duong)), 1)
    n_neg = max(n - n_pos, 1)
    for a in (0.65, 0.70, 0.75, 0.80):
        pw.append(dict(co_mau=n, n_duong=n_pos, n_am=n_neg, auc_gia_dinh=a,
                       cong_suat=power_auc(n_pos, n_neg, a)))
pwt = pd.DataFrame(pw)
pwt.to_csv(out / "cong_suat.csv", index=False, encoding="utf-8-sig")
print(pwt.pivot(index="co_mau", columns="auc_gia_dinh", values="cong_suat").to_string(
    float_format=lambda v: f"{v:.3f}"))

print()
print("Ghi chú: file nguy_co_vincart_*_PRIVATE.csv chứa số đo của bệnh nhân, là tài liệu "
      "nội bộ, không đưa lên kho mã nguồn công khai.")
print("Đã ghi xong results/nv6_vin/")
