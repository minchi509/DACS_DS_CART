"""Đọc và làm sạch dữ liệu công khai axi-cel của Stanford (Good et al., Nat Med 2022).

Nguồn: Good Z, Spiegel JY, Sahaf B và cộng sự, Nat Med 2022, doi:10.1038/s41591-022-01960-7;
dữ liệu nộp tại Stanford Digital Repository, doi:10.25740/qb215vz6111 (giấy phép ODC PDDL 1.0).
Ba file: Yescarta-Cohort-Data.csv (nhóm khám phá, 32 BN), Yescarta-Validation-Cohort-Data.csv
(nhóm kiểm chứng, 36 BN), Yescarta-qPCR-Results.csv (qPCR CAR, 31 BN nhóm khám phá).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CART_DAYS = (7, 14, 21, 28)
FLOOR_NOTE = "giá trị 0 tế bào/µL thay bằng một nửa giá trị dương nhỏ nhất của cả bộ (giới hạn phát hiện)"


def _read(path):
    d = pd.read_csv(path, encoding="latin-1", dtype=str)
    d = d[pd.to_numeric(d["Patient ID"], errors="coerce").notna()].copy()   # bỏ dòng chú thích cuối file
    d.columns = [c.replace("�", "µ").replace("Â", "").replace("ï¿½", "µ").strip() for c in d.columns]
    d = d.replace({"NA": np.nan, "ND": np.nan, "": np.nan})
    return d


def _yesno(s):
    return s.map({"Yes": 1, "No": 0, "1": 1, "0": 0}).astype(float)


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def _cart_col(d, kind, day):
    pref = {"total": "CAR T cells/", "cd4": "CD4+ CAR T cells/", "cd8": "CD8+ CAR T cells/"}[kind]
    hit = [c for c in d.columns if c.startswith(pref) and f"(day {day})" in c]
    return _num(d[hit[0]]) if hit else pd.Series(np.nan, index=d.index)


def clean(discovery_csv, validation_csv, qpcr_csv=None):
    """Trả về (patients, cart_long, qpcr_long, log). patients: 1 dòng/BN, cột chuẩn hoá."""
    log = []
    frames = []
    for cohort, path in [("discovery", discovery_csv), ("validation", validation_csv)]:
        d = _read(path)
        out = pd.DataFrame(index=range(len(d)))
        out["patient_id"] = "S" + d["Patient ID"].astype(int).astype(str).str.zfill(3).values
        out["cohort"] = cohort
        out["age"] = _num(d["Age (years)"]).values
        out["male"] = d["Sex"].map({"M": 1, "F": 0}).astype(float).values
        out["ecog"] = _num(d["ECOG score"]).values
        dis = d["Disease type"].values
        out["disease"] = dis
        out["dis_TFL"] = (dis == "TFL").astype(float)
        out["dis_PMBCL"] = (dis == "PMBCL").astype(float)
        out["double_expressor"] = _yesno(d["Double expressor"]).values
        out["double_hit"] = _yesno(d["Double hit"]).values
        out["gcb"] = d["Cell of origin"].map({"GCB": 1, "Non-GCB": 0}).astype(float).values
        out["stage"] = _num(d["Stage"]).values
        out["ipi"] = _num(d["IPI"]).values
        out["prior_lines"] = _num(d["Lines of therapy"]).values
        out["bulky"] = _yesno(d["Bulky disease"]).values
        out["prior_sct"] = _yesno(d["Prior SCT"]).values
        out["cmv_pos"] = d["CMV status"].map({"+": 1, "-": 0}).astype(float).values
        out["crs_grade"] = _num(d["Max CRS"]).values
        out["icans_grade"] = _num(d["Max ICANS"]).values
        out["resp_30d"] = d["Response (30 days)"].values
        out["resp_3m"] = d["Response (3 months)"].values
        out["resp_6m"] = d["Response (6 months)"].values
        out["pd_event"] = d["PD"].map({"Yes": 1, "No": 0, "1": 1, "0": 0}).astype(float).values
        out["pd_days"] = _num(d["Days to PD*"]).values
        out["death_event"] = d["Death"].map({"Yes": 1, "No": 0, "1": 1, "0": 0}).astype(float).values
        out["death_days"] = _num(d["Days to Death*"]).values
        out["pre_ld_ldh"] = _num(d["Pre_LD_LDH"]).values if "Pre_LD_LDH" in d else np.nan
        for day in CART_DAYS:
            for kind in ("total", "cd4", "cd8"):
                out[f"cart_{kind}_d{day}"] = _cart_col(d, kind, day).values
        frames.append(out)
        n_nd = int((pd.read_csv(path, encoding="latin-1", dtype=str) == "ND").sum().sum())
        log.append(dict(cohort=cohort, issue=f"{len(d)} BN; {n_nd} ô ghi 'ND' (không xác định) chuyển thành thiếu",
                        action="NA/ND -> NaN"))
    P = pd.concat(frames, ignore_index=True).set_index("patient_id")
    P["crs_ge2"] = (P.crs_grade >= 2).astype(float).where(P.crs_grade.notna())
    P["icans_ge2"] = (P.icans_grade >= 2).astype(float).where(P.icans_grade.notna())
    if P.index.duplicated().any():
        raise ValueError("Trùng mã BN giữa hai nhóm")
    log.append(dict(cohort="both", issue="Mã BN hai nhóm không trùng nhau", action="gộp thành 68 dòng"))
    tmz = P.index[P.disease == "TMZ"].tolist()
    if tmz:
        log.append(dict(cohort="validation", issue=f"Loại bệnh 'TMZ' (không có trong chú thích file) ở {tmz}",
                        action="giữ nguyên, không vào nhóm TFL/PMBCL"))
    # CAR-T tổng: log10 với sàn phát hiện
    tot = P[[f"cart_total_d{d}" for d in CART_DAYS]]
    pos_min = tot[tot > 0].min().min()
    floor = pos_min / 2
    n0 = int((tot == 0).sum().sum())
    log.append(dict(cohort="both", issue=f"{n0} giá trị CAR-T = 0 tế bào/µL", action=f"{FLOOR_NOTE} = {floor:g}"))
    rows = []
    for pid, r in P.iterrows():
        for d in CART_DAYS:
            v = r[f"cart_total_d{d}"]
            if pd.notna(v):
                rows.append(dict(patient_id=pid, cohort=r.cohort, day=d, cart_per_uL=v,
                                 log10_cart=np.log10(max(v, floor)), at_floor=int(v <= 0)))
    L = pd.DataFrame(rows)
    Q = None
    if qpcr_csv:
        q = pd.read_csv(qpcr_csv)
        nna = int(q.Copy_Number_per50ng.isna().sum())
        q["patient_id"] = "S" + q.Patient_ID.astype(int).astype(str).str.zfill(3)
        q["day"] = q.Day.str.replace("D", "").astype(int)
        Q = (q.dropna(subset=["Copy_Number_per50ng"]).groupby(["patient_id", "day"]).Copy_Number_per50ng
             .agg(["mean", "std", "count"]).reset_index()
             .rename(columns={"mean": "car_copies_per50ng", "std": "sd_replicates", "count": "n_replicates"}))
        log.append(dict(cohort="discovery", issue=f"qPCR: {nna} lần lặp kỹ thuật thiếu số",
                        action="bỏ lần lặp đó, lấy trung bình các lần còn lại"))
    return P, L, Q, pd.DataFrame(log)


def cart_matrix(L, ids, days=CART_DAYS):
    """(n, len(days)) log10 CAR-T theo thứ tự ids; NaN nếu không đo."""
    M = L.pivot_table(index="patient_id", columns="day", values="log10_cart").reindex(ids)
    return M.reindex(columns=list(days)).values.astype(float)
