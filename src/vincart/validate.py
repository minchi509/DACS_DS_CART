"""Kiểm tra dữ liệu đã làm sạch bằng cách tính lại các số liệu đã công bố trong bài báo [1].

Nếu mã bệnh nhân bị nhầm, ngày bị đảo hoặc đơn vị bị sai, các số này sẽ lệch ngay.
Mỗi chỉ tiêu có dung sai làm tròn; ``run_checks(strict=True)`` dừng chương trình nếu lệch.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _med_rng(s, nd=1):
    s = pd.Series(s).dropna()
    return f"{s.median():.{nd}f} ({s.min():.{nd}f}-{s.max():.{nd}f})"


def igg_near_d180(long, window=45):
    ig = long[(long.variable == "igg") & (long.day_source == "exact_date")].copy()
    ig["dist"] = (ig.day - 180).abs()
    ig = ig[ig.dist <= window].sort_values("dist").groupby("patient_id").head(1)
    return ig.set_index("patient_id")["value"]


def checks(P: pd.DataFrame, L: pd.DataFrame):
    A, N = P[P.diagnosis == "ALL"], P[P.diagnosis == "NHL"]
    ig180 = igg_near_d180(L)
    rows = [
        # (chỉ tiêu, bài báo, tính lại, khớp?)
        ("Tuổi ALL, trung vị (khoảng)", "14 (5-50)", _med_rng(A.age, 0), None),
        ("Tuổi NHL, trung vị (khoảng)", "41 (32-55)", _med_rng(N.age, 0), None),
        ("Số BN nam ALL / NHL", "3 / 4", f"{(A.sex=='Male').sum()} / {(N.sex=='Male').sum()}", None),
        ("Liều CAR-T toàn bộ (triệu/kg)", "1.90 (0.83-2.17)", _med_rng(P.dose_excel, 2), None),
        ("CRS bất kỳ ALL / NHL", "6 / 7", f"{A.crs_any.sum()} / {N.crs_any.sum()}", None),
        ("CRS mức >=3 ALL / NHL", "0 / 1", f"{A.crs_ge3.sum()} / {N.crs_ge3.sum()}", None),
        ("ICANS ALL / NHL", "1 / 1", f"{(A.icans_grade>0).sum()} / {(N.icans_grade>0).sum()}", None),
        ("Tocilizumab ALL / NHL", "6 / 3", f"{A.tocilizumab.sum()} / {N.tocilizumab.sum()}", None),
        ("Dexamethasone ALL / NHL", "2 / 1", f"{A.steroid.sum()} / {N.steroid.sum()}", None),
        ("CR ALL ngày 30 / 90 / 180 (%)", "100 / 75 / 62.5",
         " / ".join(f"{100*(A[c]=='CR').mean():g}" for c in ("resp_d30", "resp_d90", "resp_d180")), None),
        ("CR NHL ngày 90 / 180 (%)", "87.5 / 87.5",
         " / ".join(f"{100*(N[c]=='CR').mean():g}" for c in ("resp_d90", "resp_d180")), None),
        ("Đỉnh CAR-T ALL (tế bào/µL)", "658.9 (54.0-1680.6)", _med_rng(A.cart_peak), None),
        ("Đỉnh CAR-T NHL (tế bào/µL)", "1278.2 (82.9-6529.3)", _med_rng(N.cart_peak), None),
        ("CAR-T ngày 180 ALL, n=6", "2.99 (0.80-11.12)", _med_rng(A.cart_d180, 2), None),
        ("CAR-T ngày 180 NHL, n=8", "3.32 (0.25-47.36)", _med_rng(N.cart_d180, 2), None),
        ("IgG ban đầu, n=16 (mg/dL)", "990.5 (524.0-1774.9)", _med_rng(P.igg_baseline), None),
        ("IgG quanh ngày 180, n=13 (mg/dL)", "314.0 (120.0-1170.0)",
         _med_rng(ig180) + f", n={len(ig180)}", None),
        ("BN ALL hồi phục tế bào B (>=50/µL) đến D180", "BN06, BN10",
         ", ".join(sorted(A.index[A.bcell_recovered_by_d180 == 1])), None),
        ("BN NHL hồi phục tế bào B đến D180", "0", str(int(N.bcell_recovered_by_d180.sum())), None),
        ("Ngày tái phát BN03 / BN07", "91 / 83",
         f"{P.loc['BN03','relapse_day']:.0f} / {P.loc['BN07','relapse_day']:.0f}", None),
        ("Ngày tử vong BN03 / BN07 / BN05", "510 / 106 / 221",
         f"{P.loc['BN03','death_day']:.0f} / {P.loc['BN07','death_day']:.0f} / {P.loc['BN05','death_day']:.0f}", None),
        ("Theo dõi trung bình ALL / NHL (tháng, 30 ngày/tháng)", "12.9 / 10.4",
         f"{(A.followup_days/30).mean():.1f} / {(N.followup_days/30).mean():.1f}", None),
    ]
    df = pd.DataFrame(rows, columns=["chi_tieu", "bai_bao", "tinh_lai", "ket_qua"])

    def norm(x):
        return [float(v) for v in __import__("re").findall(r"-?\d+\.?\d*", x.split(", n=")[0])]

    res = []
    for _, r in df.iterrows():
        a, b = r.bai_bao, r.tinh_lai
        if any(ch.isalpha() for ch in a.replace("BN", "")):
            ok = a == b
        else:
            na, nb = norm(a), norm(b)
            tol = [max(0.011, 0.0051 * abs(x)) if "." in s else 0.5
                   for x, s in zip(na, __import__("re").findall(r"-?\d+\.?\d*", a))]
            ok = len(na) == len(nb) and all(abs(x - y) <= t for x, y, t in zip(na, nb, tol))
            if ok and a != b.split(", n=")[0]:
                ok = "khớp (lệch làm tròn)"
        res.append("khớp" if ok is True else (ok if ok else "LỆCH"))
    df["ket_qua"] = res
    return df


def run_checks(P, L, strict=True):
    df = checks(P, L)
    bad = df[df.ket_qua == "LỆCH"]
    if strict and len(bad):
        raise AssertionError("Dữ liệu làm sạch không khớp bài báo:\n" + bad.to_string())
    return df
