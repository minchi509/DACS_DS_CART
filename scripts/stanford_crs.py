"""NV4 trên Stanford (axi-cel, LBCL): kiểm chứng ngoài nhóm khám phá <-> nhóm kiểm chứng cho CRS >=2 và
ICANS >=2, hai bộ biến (14 biến, 5 biến chung với VinCART), 5 mô hình + mốc đoán lớp đa số.

Hai nhóm của Stanford là hai đợt bệnh nhân khác nhau, không trùng ID: học trên một nhóm, kiểm tra trên
nhóm kia, rồi đảo chiều. Điền thiếu, chuẩn hoá nằm trong Pipeline nên chỉ học trên nhóm huấn luyện.
Chạy: python scripts/stanford_crs.py results/stanford/stanford_patients.csv results/stanford/crs_icans_external_validation.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from transfer import crs  # noqa: E402

N_PERM, N_BOOT, SEED = 200, 1000, 0


def main():
    sp, out = sys.argv[1], sys.argv[2]
    P = pd.read_csv(sp)
    rows = []
    for lab in ["crs_ge2", "icans_ge2"]:
        for fs_name, fs in [("Đầy đủ (14 biến)", crs.FULL), ("Chung với VinCART (5 biến)", crs.SHARED)]:
            for a, b in [("discovery", "validation"), ("validation", "discovery")]:
                A, B = P[(P.cohort == a) & P[lab].notna()], P[(P.cohort == b) & P[lab].notna()]
                ya, yb = A[lab].values.astype(int), B[lab].values.astype(int)
                mods = {"Đoán lớp đa số": DummyClassifier(strategy="prior")}
                mods.update(crs.models(SEED))
                for name, m in mods.items():
                    p = clone(m).fit(A[fs].values.astype(float), ya).predict_proba(B[fs].values.astype(float))[:, 1]
                    ev = crs.evaluate(yb, p)
                    if name == "Đoán lớp đa số":
                        pp, lo, hi = np.nan, np.nan, np.nan
                    else:
                        pp = crs.perm_p_auc(yb, p, n=N_PERM, seed=SEED)
                        lo, hi = crs.boot_ci_auc(yb, p, n=N_BOOT, seed=SEED)
                    rows.append(dict(nhan=lab, bo_bien=fs_name, huan_luyen=a, kiem_tra=b, mo_hinh=name, **ev,
                                     perm_p=pp, ci_lo=lo, ci_hi=hi))
    R = pd.DataFrame(rows)
    R.to_csv(out, index=False)
    print(R.pivot_table(index="mo_hinh", columns=["nhan", "bo_bien", "huan_luyen"], values="auc").round(3).to_string())


if __name__ == "__main__":
    main()
