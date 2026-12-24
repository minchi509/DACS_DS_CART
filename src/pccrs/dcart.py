"""Đọc dữ liệu động học CAR-T công bố kèm bài báo dCAR-T (Nature Communications 2026).

Dữ liệu nguồn gộp theo khoảng ngày chứ không theo từng ngày, nên mỗi khoảng được quy về
điểm giữa khoảng. Bộ này chỉ dùng làm tập kiểm định ngoài cho bài toán dự báo động học.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# (nhãn trong file, điểm giữa khoảng tính theo ngày)
BINS = [("1-5", 3.0), ("6-10", 8.0), ("11-20", 15.5), ("21-40", 30.5), ("41-60", 50.5),
        ("61-100", 80.5), ("101-200", 150.5), ("201-300", 250.5), ("301-400", 350.5)]
BIN_LABELS = {b: m for b, m in BINS}


def _norm_bin(s):
    s = str(s).strip().replace("＞", ">").replace("－", "-")
    return s


def read_arm(path, sheet, header_row, first_col, n_patient, prefix):
    """Đọc một nhánh điều trị từ bảng ngày x bệnh nhân."""
    d = pd.read_excel(path, sheet_name=sheet, header=None)
    names = [str(x) for x in d.iloc[header_row, first_col:first_col + n_patient].tolist()]
    rows = []
    for i in range(header_row + 1, len(d)):
        lab = _norm_bin(d.iloc[i, 0])
        if lab not in BIN_LABELS:
            continue
        day = BIN_LABELS[lab]
        for j, nm in enumerate(names):
            v = pd.to_numeric(d.iloc[i, first_col + j], errors="coerce")
            if pd.notna(v):
                rows.append(dict(patient_id=f"{prefix}{nm}", khoang_ngay=lab, day=day,
                                 cart_per_uL=float(v)))
    return pd.DataFrame(rows)


def clean(path):
    """Trả về (long, log). long: patient_id, khoang_ngay, day, cart_per_uL, log10_cart, arm."""
    log = []
    arms = []
    a = read_arm(path, "Fig.4a", 0, 2, 23, "D")
    a["arm"] = "dCAR-T"
    arms.append(a)
    log.append(dict(muc="doc_nhanh", chi_tiet=f"Nhánh dCAR-T: {a.patient_id.nunique()} bệnh nhân, "
                                              f"{len(a)} số đo", nguon="Fig.4a"))
    try:
        b = read_arm(path, "Fig.4d", 1, 24, 8, "T")
        b["arm"] = "TanCAR7"
        arms.append(b)
        log.append(dict(muc="doc_nhanh", chi_tiet=f"Nhánh TanCAR7: {b.patient_id.nunique()} "
                                                  f"bệnh nhân, {len(b)} số đo", nguon="Fig.4d"))
    except Exception as e:                                    # pragma: no cover
        log.append(dict(muc="doc_nhanh", chi_tiet=f"Không đọc được nhánh TanCAR7: {e}",
                        nguon="Fig.4d"))

    long = pd.concat(arms, ignore_index=True)
    pos = long.loc[long.cart_per_uL > 0, "cart_per_uL"]
    floor = float(pos.min()) / 2 if len(pos) else 1e-3
    n0 = int((long.cart_per_uL <= 0).sum())
    long["log10_cart"] = np.log10(long.cart_per_uL.clip(lower=floor))
    long["at_floor"] = (long.cart_per_uL <= 0).astype(int)
    log.append(dict(muc="chan_trai", chi_tiet=(
        f"{n0} số đo bằng 0 tế bào/µL được coi là dưới ngưỡng phát hiện và thay bằng "
        f"{floor:g}, tức một nửa giá trị dương nhỏ nhất của cả bộ"), nguon="mọi nhánh"))
    log.append(dict(muc="quy_doi_thoi_gian", chi_tiet=(
        "Dữ liệu nguồn gộp theo khoảng ngày; mỗi khoảng quy về điểm giữa "
        "(1-5 thành 3; 6-10 thành 8; 11-20 thành 15,5; 21-40 thành 30,5)"), nguon="mọi nhánh"))
    return long, pd.DataFrame(log)


def matrix(long, in_days, out_days, arm=None):
    """Ma trận (n, k_in + k_out) log10 CAR-T tại các điểm giữa khoảng, chỉ giữ bệnh nhân có
    đủ số đo ở mọi mốc đầu vào và đầu ra."""
    sub = long if arm is None else long[long.arm == arm]
    days = list(in_days) + list(out_days)
    w = sub.pivot_table(index="patient_id", columns="day", values="log10_cart", aggfunc="mean")
    w = w.reindex(columns=days)
    w = w.dropna()
    return w.values, list(w.index)
