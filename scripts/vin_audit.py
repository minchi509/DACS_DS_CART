"""Kiểm toán CRS của trung tâm: so số ca quan sát với số ca kỳ vọng theo mô hình CIBMTR.

    python scripts/vin_audit.py --cibmtr data/cibmtr/in2001b_all.sas7bdat \
        --vin_patients results/task2/cart_patients.csv --out results/cibmtr_private

Ra 4 file: vin_oe_PRIVATE.csv, vin_grade_distribution.csv, audit_power.csv, audit_summary.json.
Chỉ file có chữ PRIVATE mới chứa thông tin mức bệnh nhân; ba file còn lại là số tổng hợp.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from transfer import audit as au  # noqa: E402
from transfer import cibmtr as cb  # noqa: E402
from cibmtr_crs import make_models  # noqa: E402

MODELS = ["LogisticRegression", "XGBoost", "RandomForest"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cibmtr", default=str(ROOT / "data/cibmtr/in2001b_all.sas7bdat"))
    ap.add_argument("--vin_patients", default=str(ROOT / "results/task2/cart_patients.csv"))
    ap.add_argument("--out", default=str(ROOT / "results/cibmtr_private"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    D, _ = cb.clean(a.cibmtr)
    V = cb.vincart_shared(pd.read_csv(a.vin_patients))
    fs = cb.VIN_SHARED

    # 1. O/E cho từng nhãn, từng mô hình (mô hình học trên TOÀN BỘ CIBMTR, không gộp dòng với Vin)
    rows, per = [], []
    for lab in ["crs_any", "crs_ge3"]:
        d = D[D[lab].notna()]
        for name in MODELS:
            mdl = make_models(a.seed)[name].fit(d[fs].values.astype(float), d[lab].values.astype(int))
            p = mdl.predict_proba(V[fs].values.astype(float))[:, 1]
            y = V[lab].values.astype(int)
            r = au.oe_ratio(y, p)
            rows.append(dict(nhan=lab, mo_hinh=name, ti_le_cibmtr=float(d[lab].mean()), **r))
            per.append(pd.DataFrame(dict(patient_id=V.patient_id, nhan=lab, mo_hinh=name, p=p, y=y)))
    OE = pd.DataFrame(rows)
    OE.to_csv(out / "vin_oe.csv", index=False)
    pd.concat(per).to_csv(out / "vin_oe_PRIVATE.csv", index=False)
    print(OE.round(3).to_string(), "\n")

    # 2. So cả phân bố độ CRS (chưa hiệu chỉnh cơ cấu bệnh nhân)
    dd = D[D.crs_ge3.notna()]
    pi = np.array([(dd.crs_any == 0).sum(), ((dd.crs_any == 1) & (dd.crs_ge3 == 0)).sum(), (dd.crs_ge3 == 1).sum()])
    g = V.crs_grade.fillna(0).values
    obs = np.array([(g == 0).sum(), ((g >= 1) & (g <= 2)).sum(), (g >= 3).sum()])
    gd = au.grade_distribution_test(obs, pi)
    pd.DataFrame([dict(muc=m, quan_sat=o, ky_vong=e, ti_le_cibmtr=round(c / pi.sum(), 4))
                  for m, o, e, c in zip(["không CRS", "độ 1-2", "độ >=3"], gd["observed"], gd["expected"], pi)]
                 ).to_csv(out / "vin_grade_distribution.csv", index=False)
    print("Phân bố độ CRS, p =", gd["p_value"], "(chưa hiệu chỉnh cơ cấu bệnh nhân)\n")

    # 3. Công suất: trung tâm cần bao nhiêu bệnh nhân
    ns = [8, 16, 30, 50, 75, 100, 150, 200, 300]
    pw = []
    for lab, rate in [("crs_any", float(D.crs_any.mean())), ("crs_ge3", float(D[D.crs_ge3.notna()].crs_ge3.mean()))]:
        for oe_t in [0.5, 0.7, 1.5]:
            for r in au.power_curve(rate, oe_t, ns, seed=a.seed):
                pw.append(dict(nhan=lab, ti_le_ky_vong=round(rate, 4), oe_muc_tieu=oe_t, **r))
    PW = pd.DataFrame(pw)
    PW.to_csv(out / "audit_power.csv", index=False)
    for lab in ["crs_any", "crs_ge3"]:
        s = PW[(PW.nhan == lab) & (PW.oe_muc_tieu == 0.5)]
        n80 = s[s.power >= 0.8].n.min() if (s.power >= 0.8).any() else None
        print(f"{lab}: cần n = {n80} để có công suất 80% phát hiện O/E = 0,5")

    json.dump(dict(grade_distribution=gd,
                   oe=OE.to_dict("records"),
                   n_cibmtr_crs_any=int(D.crs_any.notna().sum()),
                   n_cibmtr_crs_ge3=int(D.crs_ge3.notna().sum()),
                   n_vin=int(len(V))),
              open(out / "audit_summary.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
