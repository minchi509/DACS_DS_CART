"""Ba phân tích bổ sung trên CIBMTR, dùng cùng cách chia tập theo thời gian như cibmtr_crs.py.

1. Mô hình thứ bậc (ordinal) cho độ CRS 3 mức, so với mô hình nhị phân.
2. Đường quyết định lâm sàng (decision curve analysis): mô hình có ích hơn "điều trị tất cả"
   hay "không điều trị ai" ở những ngưỡng nguy cơ nào.
3. Biến nào đáng thu thập thêm: thêm từng biến CIBMTR mà Vin chưa có vào bộ 5 biến chung,
   đo mức tăng AUC kiểm định chéo trên TẬP HỌC (không nhìn tập kiểm tra).

    python scripts/cibmtr_extras.py --cibmtr data/cibmtr/in2001b_all.sas7bdat --out results/cibmtr_private
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from transfer import audit as au  # noqa: E402
from transfer import cibmtr as cb  # noqa: E402
from transfer.ordinal import OrdinalLogistic, lr_test_po  # noqa: E402
from cibmtr_crs import make_models  # noqa: E402


def ordinal_cv_auc(X, y3, reps, seed):
    """AUC kiểm định chéo của mô hình thứ bậc cho hai nhãn suy ra: >=1 và >=2."""
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=reps, random_state=seed)
    oof1 = np.zeros((reps, len(y3))); oof2 = np.zeros((reps, len(y3)))
    for k, (a, b) in enumerate(rskf.split(X, y3)):
        r = k // 5
        imp = SimpleImputer(strategy="median").fit(X[a])
        m = OrdinalLogistic().fit(imp.transform(X[a]), y3[a])
        Xb = imp.transform(X[b])
        oof1[r, b] = m.predict_ge(Xb, 1)
        oof2[r, b] = m.predict_ge(Xb, 2)
    return (np.array([roc_auc_score((y3 >= 1).astype(int), oof1[r]) for r in range(reps)]),
            np.array([roc_auc_score((y3 >= 2).astype(int), oof2[r]) for r in range(reps)]))


def binary_cv_auc(X, y, reps, seed):
    from sklearn.base import clone
    from sklearn.linear_model import LogisticRegression
    mdl = Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler()),
                    ("c", LogisticRegression(C=1, max_iter=2000))])
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=reps, random_state=seed)
    oof = np.zeros((reps, len(y)))
    for k, (a, b) in enumerate(rskf.split(X, y)):
        oof[k // 5, b] = clone(mdl).fit(X[a], y[a]).predict_proba(X[b])[:, 1]
    return np.array([roc_auc_score(y, oof[r]) for r in range(reps)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cibmtr", default=str(ROOT / "data/cibmtr/in2001b_all.sas7bdat"))
    ap.add_argument("--out", default=str(ROOT / "results/cibmtr_private"))
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    D, _ = cb.clean(a.cibmtr)
    d = D[D.crs_ge3.notna()].reset_index(drop=True)
    tr, te = d[d.period == "2017-2019"], d[d.period == "2020-2022"]
    fs5, fs14 = cb.VIN_SHARED, cb.FULL
    y3_tr = (tr.crs_any.values + tr.crs_ge3.values).astype(int)      # 0, 1, 2
    y3_te = (te.crs_any.values + te.crs_ge3.values).astype(int)

    # ---------- 1. mô hình thứ bậc ----------
    rows = []
    for nm, fs in [("5 biến chung", fs5), ("14 biến", fs14)]:
        Xtr, Xte = tr[fs].values.astype(float), te[fs].values.astype(float)
        a1, a2 = ordinal_cv_auc(Xtr, y3_tr, a.reps, a.seed)
        imp = SimpleImputer(strategy="median").fit(Xtr)
        m = OrdinalLogistic().fit(imp.transform(Xtr), y3_tr)
        Xte_i = imp.transform(Xte)
        t1 = roc_auc_score((y3_te >= 1).astype(int), m.predict_ge(Xte_i, 1))
        t2 = roc_auc_score((y3_te >= 2).astype(int), m.predict_ge(Xte_i, 2))
        b1 = binary_cv_auc(Xtr, (y3_tr >= 1).astype(int), a.reps, a.seed)
        b2 = binary_cv_auc(Xtr, (y3_tr >= 2).astype(int), a.reps, a.seed)
        po = lr_test_po(imp.transform(Xtr), y3_tr)
        rows += [dict(bo_bien=nm, nhan="có CRS", mo_hinh="Thứ bậc", cv_auc=a1.mean(), cv_sd=a1.std(), test_auc=t1),
                 dict(bo_bien=nm, nhan="có CRS", mo_hinh="Nhị phân", cv_auc=b1.mean(), cv_sd=b1.std(), test_auc=np.nan),
                 dict(bo_bien=nm, nhan="CRS >=3", mo_hinh="Thứ bậc", cv_auc=a2.mean(), cv_sd=a2.std(), test_auc=t2),
                 dict(bo_bien=nm, nhan="CRS >=3", mo_hinh="Nhị phân", cv_auc=b2.mean(), cv_sd=b2.std(), test_auc=np.nan)]
        rows[-1]["po_test_p"] = po["p_value"]
    O = pd.DataFrame(rows)
    O.to_csv(out / "cibmtr_ordinal.csv", index=False)
    print(O.round(3).to_string(), "\n")

    # ---------- 2. đường quyết định ----------
    best = make_models(a.seed)["RandomForest"].fit(tr[fs14].values.astype(float), tr.crs_ge3.values.astype(int))
    p_te = best.predict_proba(te[fs14].values.astype(float))[:, 1]
    lr5 = make_models(a.seed)["LogisticRegression"].fit(tr[fs5].values.astype(float), tr.crs_ge3.values.astype(int))
    p_te5 = lr5.predict_proba(te[fs5].values.astype(float))[:, 1]
    thr = np.arange(0.02, 0.61, 0.01)
    nb = pd.DataFrame(au.net_benefit(te.crs_ge3.values.astype(int), p_te, thr))
    nb5 = pd.DataFrame(au.net_benefit(te.crs_ge3.values.astype(int), p_te5, thr))
    DC = pd.DataFrame(dict(threshold=thr, model_14=nb.model.values, model_5=nb5.model.values,
                           treat_all=nb.treat_all.values, treat_none=0.0))
    DC.to_csv(out / "cibmtr_decision_curve.csv", index=False)
    useful = DC[(DC.model_14 > DC.treat_all) & (DC.model_14 > 0)]
    rng_txt = (f"{useful.threshold.min():.2f}-{useful.threshold.max():.2f}" if len(useful) else "không có")
    print("Mô hình 14 biến có lợi ích ròng cao hơn cả hai mốc ở ngưỡng:", rng_txt)

    # ---------- 3. biến nào đáng thu thập thêm ----------
    extra = [f for f in fs14 if f not in fs5]
    base = binary_cv_auc(tr[fs5].values.astype(float), tr.crs_ge3.values.astype(int), a.reps, a.seed)
    gains = [dict(bien="(chỉ 5 biến chung)", ten="-", cv_auc=base.mean(), cv_sd=base.std(), tang=0.0)]
    for f in extra:
        s = binary_cv_auc(tr[fs5 + [f]].values.astype(float), tr.crs_ge3.values.astype(int), a.reps, a.seed)
        gains.append(dict(bien=f, ten=cb.LABELS_VI.get(f, f), cv_auc=s.mean(), cv_sd=s.std(),
                          tang=s.mean() - base.mean()))
    full = binary_cv_auc(tr[fs14].values.astype(float), tr.crs_ge3.values.astype(int), a.reps, a.seed)
    gains.append(dict(bien="(cả 14 biến)", ten="-", cv_auc=full.mean(), cv_sd=full.std(), tang=full.mean() - base.mean()))
    G = pd.DataFrame(gains).sort_values("tang", ascending=False)
    G.to_csv(out / "cibmtr_variable_value.csv", index=False)
    print("\n", G.round(4).to_string())

    json.dump(dict(decision_curve_useful_range=rng_txt, reps=a.reps, seed=a.seed,
                   n_train=len(tr), n_test=len(te)),
              open(out / "extras_run_info.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
