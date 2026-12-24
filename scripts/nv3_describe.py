"""Nhiệm vụ 3 mở rộng: mô tả và khám phá mức luận văn -> results/nv3/

Sản phẩm:
  bang_dac_diem_vincart.csv     bảng đặc điểm VinCART theo nhóm chẩn đoán
  bang_dac_diem_pccrs.csv       bảng đặc điểm pcCRS theo nhãn CRS độ >= 2
  nca_vincart.csv               phân tích không ngăn CAR-T máu ngoại vi từng bệnh nhân
  nca_so_sanh_nhom.csv          so sánh các chỉ số không ngăn giữa các nhóm, kèm cỡ hiệu ứng
  nca_stanford.csv              phân tích không ngăn trên bộ Stanford để đối chiếu
  tuong_quan_pccrs.csv          ma trận tương quan 37 chỉ số
  cum_bien_pccrs.csv            phân cụm biến theo tương quan
  cap_bien_trung_lap.csv        cặp biến mang gần như cùng thông tin
  cum_duong_dong_hoc.csv        phân cụm hình dạng đường CAR-T của VinCART
  so_sanh_doan_he.csv           so sánh phân bố giữa VinCART, pcCRS và Stanford

Chạy:  python scripts/nv3_describe.py
"""
import common  # noqa: F401

import numpy as np
import pandas as pd
from scipy import stats

from dataqual import describe as D
from dataqual import harmonise
from pccrs.clean import LAB_VI
from vincart.config import DATA_DIR, OUT_DIR

out = OUT_DIR / "nv3"
out.mkdir(parents=True, exist_ok=True)
nv2 = OUT_DIR / "nv2"

vin_pat = pd.read_csv(OUT_DIR / "task2" / "cart_patients.csv", index_col=0)
vin_long = pd.read_csv(OUT_DIR / "task2" / "cart_cleaned.csv")
pc_pat = pd.read_csv(nv2 / "pccrs_patients.csv", index_col=0)
pc_daily = pd.read_csv(nv2 / "pccrs_daily.csv")

# =========================================================== 1. bảng đặc điểm
print("=" * 78)
print("1. BẢNG ĐẶC ĐIỂM ĐOÀN HỆ")
print("=" * 78)
num_v = ["age", "prior_lines", "dose_excel", "car_pct", "vcn", "viability_pct",
         "bm_blast_pre_pct", "il6_pre", "cart_peak", "cart_peak_day", "los_total_days"]
cat_v = ["crs_any", "crs_ge2", "crs_ge3", "tocilizumab", "steroid", "prior_hsct",
         "refractory", "bulky", "os_event"]
bt_vin = D.baseline_table(vin_pat, num_v, cat_v, group="diagnosis")
bt_vin.to_csv(out / "bang_dac_diem_vincart.csv", index=False, encoding="utf-8-sig")
print(bt_vin[["bien", "Toàn bộ", "ALL", "NHL", "p"]].to_string(index=False))

d0 = pc_daily[pc_daily.day == 0].set_index("patient_id")
pc_join = pc_pat.join(d0[["Lactate dehydrogenase", "C-reactive protein", "platelet",
                          "ferritin", "IL6", "leukocyte", "albumin"]])
bt_pc = D.baseline_table(pc_join, ["age", "prior_lines", "tumor_burden", "problast", "dose",
                                   "Lactate dehydrogenase", "C-reactive protein", "platelet",
                                   "ferritin", "IL6", "leukocyte", "albumin"],
                         ["sex_male", "child", "crs_any", "crs_ge3"], group="crs_ge2")
bt_pc.to_csv(out / "bang_dac_diem_pccrs.csv", index=False, encoding="utf-8-sig")
print()
print(bt_pc[["bien", "Toàn bộ", "0.0", "1.0", "p"]].to_string(index=False))

# =================================================== 2. phân tích không ngăn
print()
print("=" * 78)
print("2. PHÂN TÍCH KHÔNG NGĂN ĐƯỜNG ĐỘNG HỌC CAR-T")
print("=" * 78)
nca_v = D.nca_table(vin_long, "cart_count_PB", auc_to=30)
nca_v = nca_v.join(vin_pat[["diagnosis", "crs_grade", "crs_any", "outcome_group", "rr_group"]])
nca_v.to_csv(out / "nca_vincart.csv", encoding="utf-8-sig")
print(f"  VinCART, {len(nca_v)} bệnh nhân:")
for c, nhan in [("cmax", "Đỉnh (tế bào/µL)"), ("tmax", "Ngày đạt đỉnh"),
                ("auc", "Diện tích 0 đến 30 ngày"), ("t_half", "Bán rã pha giảm (ngày)")]:
    v = pd.to_numeric(nca_v[c], errors="coerce").dropna()
    print(f"    {nhan}: trung vị {v.median():.3g} (tứ phân vị {v.quantile(.25):.3g} "
          f"đến {v.quantile(.75):.3g}), n = {len(v)}")

cmp_rows = []
for c in ["cmax", "tmax", "auc", "t_half", "last_day"]:
    for gcol, g1, g2 in [("diagnosis", "ALL", "NHL"), ("rr_group", 0, 1)]:
        a = pd.to_numeric(nca_v.loc[nca_v[gcol] == g1, c], errors="coerce").dropna()
        b = pd.to_numeric(nca_v.loc[nca_v[gcol] == g2, c], errors="coerce").dropna()
        if len(a) < 3 or len(b) < 3:
            continue
        p = stats.mannwhitneyu(a, b).pvalue
        d, ci = D.cliffs_delta(a, b)
        cmp_rows.append(dict(chi_so=c, nhom=f"{gcol}: {g1} so với {g2}", n1=len(a), n2=len(b),
                             trung_vi_1=a.median(), trung_vi_2=b.median(),
                             cliff_delta=d, ci_lo=ci[0], ci_hi=ci[1], p_tho=p))
cmp = pd.DataFrame(cmp_rows)
if len(cmp):
    from vincart.vin_core import holm
    cmp["p_holm"] = holm(cmp["p_tho"].values)
cmp.to_csv(out / "nca_so_sanh_nhom.csv", index=False, encoding="utf-8-sig")
print()
print("  So sánh giữa nhóm, có hiệu chỉnh Holm:")
if len(cmp):
    print(cmp[["chi_so", "nhom", "trung_vi_1", "trung_vi_2", "cliff_delta",
               "ci_lo", "ci_hi", "p_tho", "p_holm"]].to_string(
        index=False, float_format=lambda v: f"{v:.3g}"))

# Stanford để đối chiếu
try:
    from transfer import stanford as ST
    sp, scart, sq, slog = ST.clean(DATA_DIR / "stanford" / "Yescarta-Cohort-Data.csv",
                                   DATA_DIR / "stanford" / "Yescarta-Validation-Cohort-Data.csv",
                                   DATA_DIR / "stanford" / "Yescarta-qPCR-Results.csv")
    sl = scart.rename(columns={"cart_per_uL": "value"}).assign(variable="cart_count_PB")
    nca_s = D.nca_table(sl, "cart_count_PB", auc_to=28)
    nca_s.to_csv(out / "nca_stanford.csv", encoding="utf-8-sig")
    print()
    print(f"  Stanford, {len(nca_s)} bệnh nhân: đỉnh trung vị "
          f"{pd.to_numeric(nca_s.cmax, errors='coerce').median():.3g} tế bào/µL, "
          f"ngày đạt đỉnh trung vị {pd.to_numeric(nca_s.tmax, errors='coerce').median():.0f}")
except Exception as e:                                       # pragma: no cover
    print(f"  Không chạy được phân tích không ngăn cho Stanford: {e}")

# ================================================= 3. cấu trúc tương quan
print()
print("=" * 78)
print("3. CẤU TRÚC TƯƠNG QUAN CỦA CÁC CHỈ SỐ XÉT NGHIỆM TẠI NGÀY 0")
print("=" * 78)
lab_cols = [c for c in LAB_VI if c in pc_daily.columns]
# Tương quan được tính trên số liệu ngày 0, tức một dòng cho mỗi bệnh nhân. Nếu gộp mọi ngày
# vào cùng một bảng thì hệ số tương quan trộn lẫn biến thiên giữa bệnh nhân với biến thiên
# theo thời gian trong cùng một bệnh nhân, và không diễn giải được.
pc_d0 = pc_daily[pc_daily.day == 0]
C, Z, members = D.correlation_clusters(pc_d0, lab_cols, n_cluster=6)
C.to_csv(out / "tuong_quan_pccrs.csv", encoding="utf-8-sig")
members["nhan_vi"] = members["variable"].map(LAB_VI)
members.to_csv(out / "cum_bien_pccrs.csv", index=False, encoding="utf-8-sig")
for k in sorted(members.cum.unique()):
    names = members.loc[members.cum == k, "nhan_vi"].tolist()
    print(f"  Cụm {k} ({len(names)} biến): {', '.join(names)}")

red = D.redundancy_pairs(C, rho=0.85)
red["nhan_1"] = red["bien_1"].map(LAB_VI)
red["nhan_2"] = red["bien_2"].map(LAB_VI)
red.to_csv(out / "cap_bien_trung_lap.csv", index=False, encoding="utf-8-sig")
print()
print(f"  Số cặp biến có |rho| >= 0,85: {len(red)}")
if len(red):
    print(red[["nhan_1", "nhan_2", "rho"]].head(10).to_string(index=False,
                                                              float_format=lambda v: f"{v:.3f}"))

# ======================================== 4. phân cụm hình dạng đường động học
print()
print("=" * 78)
print("4. PHÂN CỤM HÌNH DẠNG ĐƯỜNG CAR-T CỦA VinCART")
print("=" * 78)
days = [7, 10, 14, 21, 30]
Mtraj, lab, Ztraj = D.trajectory_clusters(vin_long, "cart_count_PB", days, n_cluster=3)
if len(Mtraj):
    traj = Mtraj.copy()
    traj["cum"] = lab
    traj = traj.join(vin_pat[["diagnosis", "crs_grade", "outcome_group", "cart_peak_day"]])
    traj.to_csv(out / "cum_duong_dong_hoc.csv", encoding="utf-8-sig")
    print(f"  {len(traj)} bệnh nhân có đủ 5 mốc ngày {days}")
    for k in sorted(set(lab)):
        s = traj[traj.cum == k]
        print(f"    Cụm {k}: n = {len(s)}, ngày đạt đỉnh trung vị "
              f"{pd.to_numeric(s.cart_peak_day, errors='coerce').median():.0f}, "
              f"ALL/NHL = {int((s.diagnosis == 'ALL').sum())}/{int((s.diagnosis == 'NHL').sum())}, "
              f"độ CRS trung vị {pd.to_numeric(s.crs_grade, errors='coerce').median():.1f}")
else:
    print("  Không đủ bệnh nhân có mặt ở cả 5 mốc.")

# ============================================= 5. so sánh giữa các đoàn hệ
print()
print("=" * 78)
print("5. SO SÁNH PHÂN BỐ GIỮA CÁC ĐOÀN HỆ")
print("=" * 78)
vin_map = harmonise.vin_to_pccrs(vin_pat)
pc_cmp = pc_pat.join(d0[["IL6"]].rename(columns={"IL6": "il6_d0"}))
frames = {"VinCART (16 BN)": vin_map, "pcCRS (202 BN)": pc_cmp}
cmp_tab = harmonise.compare_distributions(frames, ["age", "prior_lines", "tumor_burden",
                                                   "dose", "il6_d0"])
tyle = []
for name, df in [("VinCART", vin_pat), ("pcCRS", pc_pat)]:
    tyle.append(dict(doan_he=name, n=len(df),
                     crs_any=float(pd.to_numeric(df["crs_any"], errors="coerce").mean()),
                     crs_ge2=float(pd.to_numeric(df["crs_ge2"], errors="coerce").mean()),
                     crs_ge3=float(pd.to_numeric(df["crs_ge3"], errors="coerce").mean())))
ty = pd.DataFrame(tyle)
cmp_tab.to_csv(out / "so_sanh_doan_he.csv", index=False, encoding="utf-8-sig")
ty.to_csv(out / "ti_le_crs_doan_he.csv", index=False, encoding="utf-8-sig")
print(cmp_tab.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
print()
print(ty.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

# Kiểm định so sánh tỉ lệ CRS nặng giữa VinCART và pcCRS
k1 = int(pd.to_numeric(vin_pat["crs_ge3"], errors="coerce").sum()); n1 = len(vin_pat)
k2 = int(pd.to_numeric(pc_pat["crs_ge3"], errors="coerce").sum()); n2 = len(pc_pat)
pf = stats.fisher_exact([[k1, n1 - k1], [k2, n2 - k2]])[1]
print(f"\n  CRS độ >= 3: VinCART {k1}/{n1}, pcCRS {k2}/{n2}, kiểm định Fisher p = {pf:.4f}")
pd.DataFrame([dict(so_sanh="CRS >= 3, VinCART so với pcCRS", k1=k1, n1=n1, k2=k2, n2=n2,
                   p_fisher=pf)]).to_csv(out / "kiem_dinh_ti_le.csv", index=False,
                                         encoding="utf-8-sig")
print("\nĐã ghi xong results/nv3/")
