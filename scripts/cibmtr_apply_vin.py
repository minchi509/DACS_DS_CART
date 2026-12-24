"""Áp mô hình CRS học trên CIBMTR (toàn bộ 457 BN có độ CRS) lên 8 BN ALL của VinCART.

Không gộp dòng: VinCART không tham gia huấn luyện; chỉ đưa 5 biến chung vào mô hình đã học xong.
Vin không có ca CRS >=3, nên với nhãn này chỉ kiểm tra hiệu chuẩn tổng thể (số ca kỳ vọng so với 0 ca
quan sát); với nhãn "có CRS" tính AUC trên 8 BN.
Kết quả từng BN Vin là dữ liệu mật: lưu trong thư mục riêng, không đưa vào báo cáo.
Chạy: python scripts/cibmtr_apply_vin.py --cibmtr data/in2001b_all.sas7bdat --vin_patients results/task2/cart_patients.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from transfer import cibmtr as cb  # noqa: E402
sys.path.insert(0, str(ROOT / "scripts"))
from cibmtr_crs import make_models  # noqa: E402

# Đối chiếu y văn (số tổng hợp đã công bố, CRS độ >=3)
LITERATURE = [
    dict(nguon="Park 2018 (MSKCC, 19-28z, người lớn; độc lập với CIBMTR)", nhom="Gánh nặng cao (blast >=5% hoặc ngoài tủy)", ti_le=0.41, n=32),
    dict(nguon="Park 2018 (MSKCC, 19-28z, người lớn; độc lập với CIBMTR)", nhom="Gánh nặng thấp (blast <5%)", ti_le=0.05, n=21),
    dict(nguon="Schultz 2022 (PRWCC, tisa-cel; có thể trùng CIBMTR)", nhom="Gánh nặng cao", ti_le=0.347, n=94),
    dict(nguon="Schultz 2022 (PRWCC, tisa-cel; có thể trùng CIBMTR)", nhom="Gánh nặng thấp", ti_le=0.098, n=41),
    dict(nguon="Schultz 2022 (PRWCC, tisa-cel; có thể trùng CIBMTR)", nhom="Không phát hiện bệnh", ti_le=0.004, n=46),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cibmtr", default=str(ROOT / "data" / "cibmtr" / "in2001b_all.sas7bdat"))
    ap.add_argument("--vin_patients", default=str(ROOT / "results/task2/cart_patients.csv"))
    ap.add_argument("--out", default=str(ROOT / "results" / "cibmtr_private"))
    ap.add_argument("--models", nargs="+", default=["LogisticRegression", "XGBoost", "RandomForest"])
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    D, _ = cb.clean(a.cibmtr)
    V = cb.vincart_shared(pd.read_csv(a.vin_patients))
    fs = cb.VIN_SHARED
    per, agg = [], []
    for lab in ["crs_ge3", "crs_any"]:
        d = D[D[lab].notna()]
        mods = make_models(0)
        for name in a.models:
            if name not in mods:
                continue
            m = mods[name].fit(d[fs].values.astype(float), d[lab].values.astype(int))
            p = m.predict_proba(V[fs].values.astype(float))[:, 1]
            y = V[lab].values.astype(int)
            per.append(pd.DataFrame(dict(patient_id=V.patient_id, nhan=lab, mo_hinh=name, p=p, y=y, not_in_cr=V.not_in_cr)))
            auc = roc_auc_score(y, p) if 0 < y.sum() < len(y) else np.nan
            agg.append(dict(nhan=lab, mo_hinh=name, n_vin=len(y), su_kien_vin=int(y.sum()), auc_vin=auc,
                            so_ca_ky_vong=p.sum(), xs_khong_ca_nao=float(np.prod(1 - p)),
                            nguy_co_tb_lui_benh=p[V.not_in_cr == 0].mean(), nguy_co_tb_chua_lui_benh=p[V.not_in_cr == 1].mean(),
                            ti_le_cibmtr=d[lab].mean()))
    pd.concat(per).to_csv(out / "vin_predictions_PRIVATE.csv", index=False)
    A = pd.DataFrame(agg)
    A.to_csv(out / "vin_application_summary.csv", index=False)
    print(A.round(3).to_string())
    # đối chiếu y văn
    g = D[D.crs_ge3.notna()].groupby("burden3").crs_ge3.agg(["mean", "count"]).reset_index()
    names = {0.0: "CIBMTR: lui bệnh, MRD âm", 1.0: "CIBMTR: lui bệnh, MRD dương", 2.0: "CIBMTR: chưa lui bệnh"}
    lit = pd.DataFrame(LITERATURE + [dict(nguon="CIBMTR P-6094 (dữ liệu này)", nhom=names[r.burden3], ti_le=r["mean"],
                                          n=int(r["count"])) for _, r in g.iterrows()])
    lit.to_csv(out / "literature_comparison.csv", index=False)
    print(lit.to_string())


if __name__ == "__main__":
    main()
