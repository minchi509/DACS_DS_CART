"""Đọc và làm sạch bộ dữ liệu công khai CIBMTR P-6094 (tisagenlecleucel cho B-ALL, 469 BN).

Nguồn: CIBMTR Publicly Available Datasets, nghiên cứu IN20-01b
(Rangarajan et al., Blood Adv 2025;9(21):5489-5500, doi:10.1182/bloodadvances.2025016149).
Điều khoản CIBMTR: dữ liệu riêng tư, không chia sẻ, không sao chép, không ghép với dữ liệu bệnh nhân
khác, phải ghi nguồn CIBMTR. Vì vậy module này chỉ đọc file người dùng tự đặt trong data/ và
không ghi dữ liệu ra ngoài thư mục kết quả riêng.

Chỉ dùng biến có trước khi truyền CAR-T làm đầu vào. Các biến sau truyền (tocilizumab, corticoid,
nhiễm trùng, hồi phục bạch cầu...) không vào mô hình dự đoán.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MISSING_CODES = {99}

# Bộ biến đầy đủ (trước truyền) và bộ biến dùng chung với VinCART
FULL = ["age", "male", "karnofsky", "hct_ci", "infection_hx", "cyto_poor", "not_in_cr", "burden3",
        "prior_lines", "prior_blina", "prior_ino", "bridging", "prior_hct", "log_months_dx"]
VIN_SHARED = ["age", "male", "prior_lines", "prior_hct", "not_in_cr"]

LABELS_VI = {
    "age": "Tuổi", "male": "Giới nam", "karnofsky": "Karnofsky/Lansky thấp", "hct_ci": "HCT-CI",
    "infection_hx": "Tiền sử nhiễm trùng", "cyto_poor": "Di truyền tế bào xấu",
    "not_in_cr": "Chưa lui bệnh lúc truyền", "burden3": "Gánh nặng bệnh (3 mức)",
    "prior_lines": "Số phác đồ trước", "prior_blina": "Đã dùng blinatumomab",
    "prior_ino": "Đã dùng inotuzumab", "bridging": "Điều trị bắc cầu", "prior_hct": "Ghép trước",
    "log_months_dx": "Thời gian từ chẩn đoán (log tháng)", "dose": "Liều CAR-T (log10)",
}


def _cat(s, missing=MISSING_CODES):
    s = pd.to_numeric(s, errors="coerce")
    return s.where(~s.isin(missing))


def clean(path):
    """Trả về (df, log). df: 1 dòng/BN, cột chuẩn hoá, nhãn crs_ge3, crs_any, hypogamma, period."""
    raw = pd.read_sas(path, encoding="latin1")
    raw.columns = [c.lower() for c in raw.columns]
    log = [("rows_raw", len(raw))]
    d = pd.DataFrame(index=raw.index)
    d["id"] = raw["dummyid"].astype(int)
    d["age"] = pd.to_numeric(raw["age"], errors="coerce")
    d["male"] = (raw["sex"] == 1).astype(float)
    k = _cat(raw["karnofcat"])                    # 1: 90-100, 2: 80-89, 3: <80
    d["karnofsky"] = k - 1                        # 0, 1, 2 (cao hơn = thể trạng kém hơn)
    d["hct_ci"] = _cat(raw["hct_ci"])             # 0, 1 (1-2), 2 (3-4), 3 (>=5)
    d["infection_hx"] = _cat(raw["infcigp"])
    cy = _cat(raw["ct_cytogeneall"], {6, 8, 99})  # 1 bình thường, 2 xấu, 3 khác; 6/8 = không làm/không rõ
    d["cyto_poor"] = (cy == 2).astype(float).where(cy.notna())
    st = _cat(raw["ct_dstprgp_all"])              # 1 CR, 2 chưa CR
    d["not_in_cr"] = (st == 2).astype(float).where(st.notna())
    mrd = pd.to_numeric(raw["ct_mrdpr"], errors="coerce")   # 0 âm, 1 dương, 9 không CR, 6/7/8 không rõ
    b = pd.Series(np.nan, index=raw.index)
    b[d["not_in_cr"] == 1] = 2
    b[(d["not_in_cr"] == 0) & (mrd == 1)] = 1
    b[(d["not_in_cr"] == 0) & (mrd == 0)] = 0
    d["burden3"] = b                              # 0 CR MRD âm, 1 CR MRD dương, 2 chưa CR; CR không rõ MRD = thiếu
    d["prior_lines"] = _cat(raw["ntrtprgp"])      # 1, 2, 3, 4 (>=4)
    d["prior_blina"] = _cat(raw["ct_rxblinvpr"])
    d["prior_ino"] = _cat(raw["ct_rxinotvpr"])
    d["bridging"] = _cat(raw["ct_treatbg"])
    d["prior_hct"] = _cat(raw["ct_priorhct"])
    m = pd.to_numeric(raw["intdxct"], errors="coerce")
    d["log_months_dx"] = np.log1p(m.clip(lower=0))
    dose = pd.to_numeric(raw["cdose"], errors="coerce")
    d["dose"] = np.log10(dose.where(dose > 0))
    # nhãn
    g = _cat(raw["ct_crsgrade_h1gp"])             # 0 không, 1 độ 1-2, 2 độ >=3
    d["crs_grade_grp"] = g
    d["crs_ge3"] = (g == 2).astype(float).where(g.notna())
    d["crs_any"] = (g >= 1).astype(float).where(g.notna())
    d["hypogamma"] = _cat(raw["ct_aehgge_h1"])
    d["period"] = np.where(raw["ct_yeartxgp"] == 1, "2017-2019", "2020-2022")
    for c in FULL + ["dose", "crs_ge3", "hypogamma"]:
        log.append((f"missing_{c}", int(d[c].isna().sum())))
    log.append(("crs_ge3_events", int(d["crs_ge3"].sum())))
    return d, pd.DataFrame(log, columns=["item", "value"])


def vincart_shared(P):
    """Ánh xạ bảng bệnh nhân VinCART (chỉ ALL) sang bộ biến dùng chung với CIBMTR.

    not_in_cr: blast tủy trước truyền >= 5% (Vin không ghi bệnh ngoài tủy riêng).
    prior_lines: số phác đồ trước, gộp >= 4 thành 4 như CIBMTR."""
    A = P[P["diagnosis"] == "ALL"].copy()
    out = pd.DataFrame({
        "patient_id": A["patient_id"].values,
        "age": A["age"].astype(float).values,
        "male": (A["sex"] == "Male").astype(float).values,
        "prior_lines": A["prior_lines"].clip(upper=4).astype(float).values,
        "prior_hct": A["prior_hsct"].astype(float).values,
        "not_in_cr": (A["bm_blast_pre_pct"] >= 5).astype(float).where(A["bm_blast_pre_pct"].notna()).values,
        "crs_grade": A["crs_grade"].values,
    })
    out["crs_ge3"] = (out["crs_grade"] >= 3).astype(float)
    out["crs_any"] = (out["crs_grade"] >= 1).astype(float)
    return out
