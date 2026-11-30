"""Làm sạch dữ liệu -> results/task2/

Sản phẩm:
  cart_cleaned.csv       dạng dài: 1 dòng = 1 lần đo (patient_id, day, variable, value, ...)
  cart_patients.csv      1 dòng = 1 bệnh nhân (đặc điểm nền, sản phẩm, CRS, kết cục)
  cleaning_log.csv       nhật ký mọi chỗ sửa / mâu thuẫn, kèm ô Excel gốc
  validation_vs_paper.csv  tính lại số liệu bài báo để kiểm chứng

Chạy:  python scripts/task2_clean.py
"""
import common  # noqa: F401
from vincart.config import OUT_DIR
from vincart.cleaning import clean
from vincart.validate import run_checks

out = OUT_DIR / "task2"
out.mkdir(parents=True, exist_ok=True)
P, L, I = clean()
# gắn thông tin chung của bệnh nhân vào từng dòng (để các nhiệm vụ sau chỉ đọc 1 file)
keep = ["age", "sex", "dose_excel", "crs_grade", "crs_any", "outcome_group", "rr_group"]
Lw = L.merge(P[keep], left_on="patient_id", right_index=True, how="left")
Lw.to_csv(out / "cart_cleaned.csv", index=False, encoding="utf-8-sig")
P.drop(columns=["endotoxin_raw", "death_cause_raw"]).to_csv(out / "cart_patients.csv", encoding="utf-8-sig")
I.to_csv(out / "cleaning_log.csv", index=False, encoding="utf-8-sig")
V = run_checks(P, L, strict=True)          # dừng nếu có chỉ tiêu lệch
V.to_csv(out / "validation_vs_paper.csv", index=False, encoding="utf-8-sig")
print(f"cart_cleaned.csv: {len(Lw)} dòng x {Lw.shape[1]} cột, {Lw.patient_id.nunique()} bệnh nhân")
print(f"cart_patients.csv: {P.shape}")
print(f"cleaning_log.csv: {len(I)} mục")
print(V.to_string(index=False))
