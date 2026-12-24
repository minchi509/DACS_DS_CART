"""Nhiệm vụ 2 mở rộng: hồ sơ chất lượng dữ liệu và hoà hợp bốn nguồn -> results/nv2/

Sản phẩm:
  pccrs_patients.csv        202 bệnh nhân pcCRS, đặc điểm nền và nhãn CRS
  pccrs_daily.csv           1 dòng/bệnh nhân/ngày, 41 chỉ số xét nghiệm
  pccrs_long.csv            dạng dài
  pccrs_cleaning_log.csv    nhật ký làm sạch, kèm địa chỉ ô Excel
  pccrs_impossible.csv      các ô nằm ngoài khoảng khả dĩ về sinh lý
  missing_*.csv             bảng thiếu dữ liệu theo biến và theo ngày
  mcar_test.csv             kiểm định Little cho từng nguồn
  outliers_*.csv            ngoại lai theo quy tắc Tukey trên thang log
  censoring_*.csv           mức độ bị chặn trái ở ngưỡng phát hiện
  sampling_adherence.csv    tuân thủ lịch lấy mẫu của VinCART
  crosswalk.csv             bảng ánh xạ biến giữa bốn nguồn
  data_integrity.csv        tóm tắt kiểm tra toàn vẹn, kèm mã băm file gốc

Chạy:  python scripts/nv2_quality.py
"""
import common  # noqa: F401

import numpy as np
import pandas as pd

from dataqual import harmonise, profile
from pccrs.clean import EXCLUDED, LAB_VI, clean, file_digest
from vincart.config import DATA_DIR, OUT_DIR, PB_TIMEPOINTS

out = OUT_DIR / "nv2"
out.mkdir(parents=True, exist_ok=True)

PCCRS_XLSX = DATA_DIR / "pccrs" / "pcCRS_CAR-T.xlsx"

print("=" * 78)
print("1. LÀM SẠCH BỘ pcCRS")
print("=" * 78)
pat, daily, long, log, imp, meta = clean(PCCRS_XLSX)
lab_cols = [c for c in LAB_VI if c in daily.columns and c not in EXCLUDED]

pat.to_csv(out / "pccrs_patients.csv", encoding="utf-8-sig")
daily.to_csv(out / "pccrs_daily.csv", index=False, encoding="utf-8-sig")
long.to_csv(out / "pccrs_long.csv", index=False, encoding="utf-8-sig")
log.to_csv(out / "pccrs_cleaning_log.csv", index=False, encoding="utf-8-sig")
imp.to_csv(out / "pccrs_impossible.csv", index=False, encoding="utf-8-sig")
print(f"  {meta['n_row_raw']} dòng thô -> {meta['n_patient']} bệnh nhân, {meta['n_lab']} chỉ số")
print(f"  SHA-256 file gốc: {meta['sha256'][:16]}...")
print(f"  Số ô ngoài khoảng khả dĩ về sinh lý: {meta['n_impossible']}")
for _, r in log.iterrows():
    print(f"    [{r['muc']}] {r['chi_tiet']}")

# ---------------------------------------------------------------------------- VinCART
print()
print("=" * 78)
print("2. ĐỌC LẠI BỘ VinCART ĐÃ LÀM SẠCH")
print("=" * 78)
vin_pat = pd.read_csv(OUT_DIR / "task2" / "cart_patients.csv", index_col=0)
vin_long = pd.read_csv(OUT_DIR / "task2" / "cart_cleaned.csv")
print(f"  {len(vin_pat)} bệnh nhân, {len(vin_long)} dòng dạng dài")

# ------------------------------------------------------------------- thiếu dữ liệu
print()
print("=" * 78)
print("3. THIẾU DỮ LIỆU")
print("=" * 78)
m_pccrs = profile.missing_table(daily, lab_cols)
m_pccrs.to_csv(out / "missing_pccrs.csv", index=False, encoding="utf-8-sig")
print(f"  pcCRS: tỉ lệ thiếu cao nhất {m_pccrs.pct_missing.max():.2f} phần trăm "
      f"({(m_pccrs.pct_missing > 0).sum()}/{len(m_pccrs)} biến có ô thiếu)")

vin_wide = vin_long.pivot_table(index=["patient_id", "day"], columns="variable",
                                values="value", aggfunc="first")
m_vin = profile.missing_table(vin_wide.reset_index(), [c for c in vin_wide.columns])
m_vin.to_csv(out / "missing_vincart.csv", index=False, encoding="utf-8-sig")
print(f"  VinCART dạng rộng: {vin_wide.shape[0]} cặp (bệnh nhân, ngày) x {vin_wide.shape[1]} biến, "
      f"tỉ lệ thiếu trung vị {m_vin.pct_missing.median():.1f} phần trăm")

mb = profile.missing_by_day(daily, lab_cols)
mb.to_csv(out / "missing_by_day_pccrs.csv", index=False, encoding="utf-8-sig")

# ------------------------------------------------------------- cơ chế thiếu dữ liệu
print()
print("=" * 78)
print("4. KIỂM ĐỊNH LITTLE CHO CƠ CHẾ THIẾU HOÀN TOÀN NGẪU NHIÊN")
print("=" * 78)
mcar_rows = []
core_vin = ["cart", "bcell", "il6"]
vin_cols = [c for c in vin_wide.columns if any(k in str(c).lower() for k in core_vin)]
for name, df, cols in [(f"pcCRS ({len(lab_cols)} chỉ số, {len(daily)} dòng-ngày)", daily, lab_cols),
                       ("VinCART (chỉ số động học)", vin_wide.reset_index(), vin_cols)]:
    d2, df_, p, npat = profile.little_mcar(df, cols)
    mcar_rows.append(dict(nguon=name, d2=d2, df=df_, p=p, so_mau_hinh=npat))
    print(f"  {name}: d^2 = {d2:.1f}, bậc tự do = {df_}, p = {p:.3g}, "
          f"{npat} mẫu hình thiếu")
pd.DataFrame(mcar_rows).to_csv(out / "mcar_test.csv", index=False, encoding="utf-8-sig")

# ----------------------------------------------------------------------- ngoại lai
print()
print("=" * 78)
print("5. NGOẠI LAI THEO QUY TẮC TUKEY TRÊN THANG LOG (k = 3)")
print("=" * 78)
o_pccrs = profile.outlier_table(daily, lab_cols, log=True, k=3.0)
o_pccrs.to_csv(out / "outliers_pccrs.csv", index=False, encoding="utf-8-sig")
tot = int(daily[lab_cols].notna().sum().sum())
print(f"  pcCRS: {len(o_pccrs)} ô bị đánh dấu trên {tot} ô có giá trị "
      f"({100 * len(o_pccrs) / tot:.2f} phần trăm)")
if len(o_pccrs):
    top = o_pccrs.variable.value_counts().head(5)
    for k_, v_ in top.items():
        print(f"    {k_}: {v_} ô")

# ------------------------------------------------- giá trị bị chặn trái ở ngưỡng
print()
print("=" * 78)
print("6. GIÁ TRỊ BỊ CHẶN TRÁI Ở NGƯỠNG PHÁT HIỆN")
print("=" * 78)
c_pccrs = profile.censoring_summary(daily, lab_cols)
c_pccrs.to_csv(out / "censoring_pccrs.csv", index=False, encoding="utf-8-sig")
print(c_pccrs.head(6).to_string(index=False))

vin_cen = profile.censoring_summary(vin_wide.reset_index(), [c for c in vin_wide.columns])
vin_cen.to_csv(out / "censoring_vincart.csv", index=False, encoding="utf-8-sig")
nz = vin_cen[vin_cen.n_bang_0 > 0]
print(f"  VinCART: {len(nz)} biến có giá trị bằng 0, tổng {int(nz.n_bang_0.sum())} ô; "
      f"các ô này được coi là dưới ngưỡng phát hiện và thay bằng nửa giá trị dương nhỏ nhất")

# ------------------------------------------------------- tuân thủ lịch lấy mẫu
print()
print("=" * 78)
print("7. TUÂN THỦ LỊCH LẤY MẪU CỦA VinCART")
print("=" * 78)
exp_days = [d for _, d, _ in PB_TIMEPOINTS]
cart_rows = vin_long[vin_long.variable.astype(str).str.contains("cart", case=False, na=False)]
adh = profile.sampling_adherence(cart_rows, exp_days)
adh.to_csv(out / "sampling_adherence.csv", index=False, encoding="utf-8-sig")
by_day = adh.groupby("day").co_so_do.agg(["sum", "count"])
by_day["pct"] = (100 * by_day["sum"] / by_day["count"]).round(1)
print(by_day.to_string())

# ---------------------------------------------------------------------- hoà hợp
print()
print("=" * 78)
print("8. BẢNG ÁNH XẠ BIẾN GIỮA BỐN NGUỒN")
print("=" * 78)
cw = harmonise.crosswalk_table()
cw.to_csv(out / "crosswalk.csv", index=False, encoding="utf-8-sig")
print(f"  {len(cw)} biến chuẩn; có đủ ở cả bốn nguồn: "
      f"{int((cw.so_nguon_co == 4).sum())}; chỉ có ở một nguồn: "
      f"{int((cw.so_nguon_co == 1).sum())}")
print(cw[["ten_chuan", "so_nguon_co"]].to_string(index=False))

vin_mapped = harmonise.vin_to_pccrs(vin_pat)
vin_mapped.to_csv(out / "vincart_mapped_to_pccrs.csv", encoding="utf-8-sig")

pat_d0 = daily[daily.day == 0].set_index("patient_id")
pccrs_cmp = pat.join(pat_d0[["IL6"]].rename(columns={"IL6": "il6_d0"}))
cmp_tab = harmonise.compare_distributions(
    {"VinCART (16 BN)": vin_mapped, "pcCRS (202 BN)": pccrs_cmp},
    ["age", "prior_lines", "tumor_burden", "dose", "il6_d0"])
cmp_tab.to_csv(out / "distribution_comparison.csv", index=False, encoding="utf-8-sig")
print()
print("  So sánh phân bố VinCART với pcCRS:")
print(cmp_tab.to_string(index=False))

# ------------------------------------------------------------------ toàn vẹn
integ = pd.DataFrame([
    dict(muc="Mã băm SHA-256 của pcCRS_CAR-T.xlsx", gia_tri=meta["sha256"]),
    dict(muc="Mã băm SHA-256 của cart_raw.xlsx", gia_tri=file_digest(DATA_DIR / "cart_raw.xlsx")),
    dict(muc="Số dòng thô pcCRS", gia_tri=meta["n_row_raw"]),
    dict(muc="Số bệnh nhân pcCRS", gia_tri=meta["n_patient"]),
    dict(muc="Số chỉ số xét nghiệm pcCRS", gia_tri=meta["n_lab"]),
    dict(muc="Số ô bất khả thi về sinh lý", gia_tri=meta["n_impossible"]),
    dict(muc="Số ô ngoại lai Tukey", gia_tri=len(o_pccrs)),
    dict(muc="Số bệnh nhân VinCART", gia_tri=len(vin_pat)),
])
integ.to_csv(out / "data_integrity.csv", index=False, encoding="utf-8-sig")
print()
print("Đã ghi xong results/nv2/")
