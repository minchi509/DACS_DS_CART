"""Tầng hoà hợp bốn nguồn dữ liệu: bảng ánh xạ biến và quy đổi đơn vị.

Nguyên tắc: không gộp dòng giữa các nguồn. Bảng ánh xạ chỉ phục vụ việc áp một mô hình đã
học trên nguồn này sang nguồn khác, và phục vụ việc so sánh phân bố.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# (ten_chuan, nhan_tieng_viet, don_vi_chuan, vincart, pccrs, stanford, cibmtr, ghi_chu)
CROSSWALK = [
    ("age", "Tuổi", "năm", "age", "age", "age", "age_at_infusion",
     "Đồng nhất ở cả bốn nguồn"),
    ("sex_male", "Giới nam", "0/1", "sex", "sex", "Sex", "male",
     "VinCART và Stanford mã hoá chữ, pcCRS mã hoá chữ, CIBMTR mã hoá số"),
    ("prior_lines", "Số phác đồ điều trị trước", "lần", "prior_lines",
     "Multiline treatment", "Lines of therapy", "n_prior_lines",
     "Cùng định nghĩa là số phác đồ toàn thân trước khi thu hoạch tế bào"),
    ("prior_hsct", "Đã ghép tế bào gốc", "0/1", "prior_hsct", "", "Prior SCT",
     "prior_hsct", "pcCRS không ghi biến này"),
    ("blast_fraction", "Tỉ lệ tế bào non trong tuỷ", "tỉ lệ 0 đến 1",
     "bm_blast_pre_pct", "Tumor burden", "", "blast_pct",
     "VinCART và CIBMTR ghi theo phần trăm, phải chia 100; Stanford là u lympho nên không có"),
    ("dose_per_kg", "Liều tế bào CAR-T", "tế bào/kg", "dose_excel", "dose", "",
     "dose_cells", "Stanford dùng liều cố định 2 nhân 10^6 tế bào/kg theo hướng dẫn axi-cel"),
    ("il6_pre", "IL-6 trước truyền", "pg/mL", "il6_pre", "IL6", "", "",
     "VinCART neo theo biến cố nên chỉ mốc trước truyền là so sánh được với ngày 0 của pcCRS"),
    ("ldh", "LDH", "U/L", "", "Lactate dehydrogenase", "Pre_LD_LDH", "",
     "VinCART không xuất chỉ số này trong bản dữ liệu hiện có"),
    ("crp", "CRP", "mg/L", "", "C-reactive protein", "", "",
     "Chỉ pcCRS có; cần cho công thức m-EASIX"),
    ("platelet", "Tiểu cầu", "10^9/L", "", "platelet", "", "",
     "Chỉ pcCRS có; cần cho công thức m-EASIX"),
    ("ferritin", "Ferritin", "ng/mL", "", "ferritin", "", "",
     "Chỉ pcCRS có"),
    ("cart_day", "Số lượng CAR-T trong máu theo ngày", "tế bào/µL",
     "cart_d3, cart_d7, ...", "", "CAR T cells/µL (day 7, 14, 21, 28)", "",
     "VinCART 9 mốc tới ngày 180; Stanford 4 mốc; pcCRS và CIBMTR không đo"),
    ("crs_grade", "Độ CRS cao nhất", "0 đến 4", "crs_grade", "CRS", "Max CRS",
     "crs_grade_grouped",
     "CIBMTR gộp thành ba nhóm 0, 1 đến 2, ≥3 nên không tách được độ ≥2"),
    ("crs_onset_day", "Ngày khởi phát CRS", "ngày", "crs_onset_day",
     "suy ra từ cột CRS theo ngày", "", "", "pcCRS suy ra được từ chuỗi độ CRS hằng ngày"),
    ("icans_grade", "Độ ICANS", "0 đến 4", "icans_grade", "", "Max ICANS", "icans_grade",
     "pcCRS không ghi ICANS"),
    ("response_d30", "Đáp ứng tại ngày 30", "CR/PR/SD/PD", "resp_d30", "",
     "Response (30 days)", "best_response", "CIBMTR ghi đáp ứng tốt nhất, không theo mốc"),
]

COLS = ["ten_chuan", "nhan", "don_vi", "vincart", "pccrs", "stanford", "cibmtr", "ghi_chu"]


def crosswalk_table() -> pd.DataFrame:
    """Bảng ánh xạ biến giữa bốn nguồn."""
    t = pd.DataFrame(CROSSWALK, columns=COLS)
    t["so_nguon_co"] = t[["vincart", "pccrs", "stanford", "cibmtr"]].apply(
        lambda r: int(sum(bool(str(x).strip()) for x in r)), axis=1)
    return t


def vin_to_pccrs(vin_patients: pd.DataFrame) -> pd.DataFrame:
    """Chuyển bảng bệnh nhân VinCART sang lược đồ đặc trưng của pcCRS.

    Chỉ chuyển những biến có ở cả hai nguồn. Tỉ lệ tế bào non của VinCART ghi theo phần trăm
    nên chia cho 100 để cùng thang với cột Tumor burden của pcCRS.
    """
    v = vin_patients
    out = pd.DataFrame(index=v.index)
    out["age"] = pd.to_numeric(v["age"], errors="coerce")
    sex = v["sex"].astype(str).str.lower()
    out["sex_male"] = sex.map(lambda s: 1.0 if s.startswith(("m", "nam")) else 0.0)
    out["prior_lines"] = pd.to_numeric(v["prior_lines"], errors="coerce")
    out["tumor_burden"] = pd.to_numeric(v["bm_blast_pre_pct"], errors="coerce") / 100.0
    out["dose"] = pd.to_numeric(v["dose_excel"], errors="coerce") * 1e6   # VinCART ghi theo 10^6 tế bào/kg
    out["il6_d0"] = pd.to_numeric(v["il6_pre"], errors="coerce")
    out["crs_any"] = pd.to_numeric(v["crs_any"], errors="coerce")
    out["crs_ge2"] = pd.to_numeric(v["crs_ge2"], errors="coerce")
    out["crs_ge3"] = pd.to_numeric(v["crs_ge3"], errors="coerce")
    out["diagnosis"] = v["diagnosis"].values
    return out


def compare_distributions(frames: dict, cols) -> pd.DataFrame:
    """So sánh trung vị và tứ phân vị của cùng một biến giữa các nguồn."""
    recs = []
    for c in cols:
        for name, df in frames.items():
            if c not in df.columns:
                continue
            v = pd.to_numeric(df[c], errors="coerce").dropna()
            if not len(v):
                continue
            recs.append(dict(variable=c, nguon=name, n=len(v),
                             q25=v.quantile(0.25), median=v.median(), q75=v.quantile(0.75),
                             min=v.min(), max=v.max()))
    return pd.DataFrame(recs)
