"""Xây đặc trưng dự đoán CRS từ cửa sổ quan sát ngày 0 đến ngày L, chống rò rỉ thời gian.

Nguyên tắc chống rò rỉ: bệnh nhân chỉ được đưa vào bài toán nếu tới hết ngày L chưa đạt
ngưỡng CRS cần dự đoán. Nhãn là việc bệnh nhân có đạt ngưỡng đó ở một ngày nào đó sau ngày L
hay không. Như vậy mọi đặc trưng đều được đo trước khi biến cố xảy ra.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Nhóm đặc trưng chỉ gồm các biến VinCART cũng có, dùng để áp mô hình sang VinCART
CLINICAL = ["age", "sex_male", "prior_lines", "tumor_burden", "problast", "dose", "il6_d0"]

# Các chỉ số xét nghiệm thường quy có giá trị tiên lượng theo y văn
LAB_CORE = [
    "Lactate dehydrogenase", "C-reactive protein", "platelet", "ferritin",
    "fibrinogen", "D-dimer", "albumin", "leukocyte", "hemoglobin",
    "Lymphocyte percentage", "Neutrophil percentage", "Procalcitonin",
]
CYTOKINE = ["IL6", "IL10", "IL2", "TNFα", "IFNγ"]


def easix(ldh, platelet, creatinine):
    """Chỉ số EASIX = LDH nhân creatinin chia tiểu cầu (Luft và cộng sự)."""
    return (pd.to_numeric(ldh, errors="coerce") * pd.to_numeric(creatinine, errors="coerce")
            / pd.to_numeric(platelet, errors="coerce"))


def m_easix(ldh, platelet, crp):
    """Chỉ số m-EASIX = LDH nhân CRP chia tiểu cầu, thay creatinin bằng CRP."""
    return (pd.to_numeric(ldh, errors="coerce") * pd.to_numeric(crp, errors="coerce")
            / pd.to_numeric(platelet, errors="coerce"))


def build(patients: pd.DataFrame, daily: pd.DataFrame, last_day: int, thr: int,
          lab_cols=None, cytokines=True, slopes=True):
    """Trả về (X, y, info) cho bài toán dự đoán CRS độ >= thr khởi phát sau ngày last_day.

    X gồm: đặc trưng lâm sàng nền, giá trị xét nghiệm ở ngày last_day, mức thay đổi so với
    ngày 0 (nếu last_day > 0), và độ CRS cao nhất đã quan sát trong cửa sổ.
    """
    lab_cols = list(lab_cols if lab_cols is not None else LAB_CORE)
    if cytokines:
        lab_cols = lab_cols + [c for c in CYTOKINE if c not in lab_cols]
    lab_cols = [c for c in lab_cols if c in daily.columns]

    win = daily[daily["day"] <= last_day]
    # Bệnh nhân đã đạt ngưỡng trong cửa sổ quan sát thì không còn là bài toán dự đoán
    reached = win.groupby("patient_id")["crs_day"].max() >= thr
    have_window = win.groupby("patient_id")["day"].max() >= last_day
    keep = patients.index[(~reached.reindex(patients.index).fillna(False))
                          & have_window.reindex(patients.index).fillna(False)]

    d_last = daily[daily["day"] == last_day].set_index("patient_id")
    d_first = daily[daily["day"] == 0].set_index("patient_id")

    X = pd.DataFrame(index=keep)
    for c in ["age", "sex_male", "prior_lines", "tumor_burden", "problast", "dose"]:
        X[c] = patients.loc[keep, c].values
    X["il6_d0"] = d_first.reindex(keep)["IL6"].values if "IL6" in d_first.columns else np.nan

    for c in lab_cols:
        X[f"{c}__d{last_day}"] = d_last.reindex(keep)[c].values
    if slopes and last_day > 0:
        for c in lab_cols:
            a = pd.to_numeric(d_last.reindex(keep)[c], errors="coerce")
            b = pd.to_numeric(d_first.reindex(keep)[c], errors="coerce")
            X[f"{c}__slope"] = (np.log10(a.clip(lower=1e-6)) - np.log10(b.clip(lower=1e-6))) / max(last_day, 1)

    if {"Lactate dehydrogenase", "platelet", "C-reactive protein"} <= set(d_last.columns):
        X["m_easix"] = np.log10(m_easix(d_last.reindex(keep)["Lactate dehydrogenase"],
                                        d_last.reindex(keep)["platelet"],
                                        d_last.reindex(keep)["C-reactive protein"]).clip(lower=1e-6)).values
    if {"Lactate dehydrogenase", "platelet", "creatinine"} <= set(d_last.columns):
        X["easix"] = np.log10(easix(d_last.reindex(keep)["Lactate dehydrogenase"],
                                    d_last.reindex(keep)["platelet"],
                                    d_last.reindex(keep)["creatinine"]).clip(lower=1e-6)).values

    X["crs_max_window"] = win.groupby("patient_id")["crs_day"].max().reindex(keep).values

    onset = patients.loc[keep, f"onset_ge{thr}"]
    y = ((onset.notna()) & (onset > last_day)).astype(int)

    info = dict(last_day=last_day, thr=thr, n=len(keep), n_event=int(y.sum()),
                n_excluded_reached=int(reached.sum()),
                n_excluded_short=int((~have_window.reindex(patients.index).fillna(False)).sum()),
                n_feature=X.shape[1])
    return X, y, info


def clinical_only(X: pd.DataFrame) -> pd.DataFrame:
    """Lát cắt chỉ gồm các biến VinCART cũng có."""
    cols = [c for c in CLINICAL if c in X.columns]
    return X[cols]
