"""NV4 + NV5 trên CIBMTR P-6094 (tisagenlecleucel, B-ALL): dự đoán CRS độ >=3 (nhãn chính),
có CRS và hạ gamma globulin (nhãn phụ) từ biến trước truyền.

Chống rò rỉ:
  * Kiểm định ngoài theo thời gian: học trên BN truyền 2017-2019, kiểm tra MỘT lần trên 2020-2022.
  * Chọn mô hình chỉ dựa vào kiểm định chéo (5-fold lặp R lần) TRÊN TẬP HỌC.
  * Điền thiếu, chuẩn hoá nằm trong Pipeline nên được học lại trong từng fold.
  * Ngưỡng phân loại lấy từ dự đoán ngoài-fold của tập học (Youden), không nhìn tập kiểm tra.

Chạy:  python scripts/cibmtr_crs.py --cibmtr data/in2001b_all.sas7bdat --out results/cibmtr_private
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, brier_score_loss, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from transfer import cibmtr as cb                                   # noqa: E402
from transfer.crs import boot_ci_auc, exact_shapley_batch, perm_p_auc  # noqa: E402
from vincart import crs_model as cm                                  # noqa: E402

FEATURE_SETS = {"Đầy đủ (14 biến)": cb.FULL, "Chung với Vin (5 biến)": cb.VIN_SHARED,
                "Chỉ tình trạng lui bệnh": ["not_in_cr"]}
LABELS = {"crs_ge3": "CRS độ ≥3", "crs_any": "Có CRS", "hypogamma": "Hạ gamma globulin"}


def make_models(seed):
    try:
        import xgboost  # noqa: F401
        use_xgb = True
    except ImportError:
        use_xgb = False
    m = cm.models(seed, use_xgboost=use_xgb)                        # cùng siêu tham số báo cáo chính
    m["Lasso-Logistic (L1)"] = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()),
                                         ("clf", LogisticRegression(penalty="l1", C=0.5, solver="liblinear"))])
    m["Đoán lớp đa số"] = DummyClassifier(strategy="prior")
    return m


def metrics(y, p, thr):
    yhat = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    return dict(auc=roc_auc_score(y, p) if len(set(y)) > 1 else np.nan, accuracy=accuracy_score(y, yhat),
                precision=precision_score(y, yhat, zero_division=0), recall=recall_score(y, yhat, zero_division=0),
                specificity=tn / (tn + fp) if tn + fp else np.nan, f1=f1_score(y, yhat, zero_division=0),
                brier=brier_score_loss(y, p), TP=int(tp), FP=int(fp), TN=int(tn), FN=int(fn), threshold=thr)


def calibration(y, p):
    lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    m = LogisticRegression(C=1e6, max_iter=1000).fit(lp[:, None], y)
    return float(m.coef_[0, 0]), float(m.intercept_[0])


def cv_oof(model, X, y, reps, seed):
    """AUC từng lần lặp và xác suất ngoài-fold (trung bình qua các lần lặp)."""
    from sklearn.base import clone
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=reps, random_state=seed)
    oof = np.zeros((reps, len(y)))
    for k, (a, b) in enumerate(rskf.split(X, y)):
        r = k // 5
        oof[r, b] = clone(model).fit(X[a], y[a]).predict_proba(X[b])[:, 1]
    aucs = [roc_auc_score(y, oof[r]) for r in range(reps)]
    return np.array(aucs), oof.mean(0)


def youden(y, p):
    fpr, tpr, thr = roc_curve(y, p)
    return float(thr[np.argmax(tpr - fpr)]) if len(thr) > 1 else 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cibmtr", default=str(ROOT / "data" / "cibmtr" / "in2001b_all.sas7bdat"))
    ap.add_argument("--out", default=str(ROOT / "results" / "cibmtr_private"))
    ap.add_argument("--reps", type=int, default=10, help="số lần lặp 5-fold trên tập học")
    ap.add_argument("--n_perm", type=int, default=200)
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shap_background", type=int, default=12)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    D, log = cb.clean(a.cibmtr)
    log.to_csv(out / "cibmtr_cleaning_log.csv", index=False)
    rows, preds, n_fits = [], [], 0
    for lab in LABELS:
        d = D[D[lab].notna()].reset_index(drop=True)
        tr, te = d[d.period == "2017-2019"], d[d.period == "2020-2022"]
        ytr, yte = tr[lab].values.astype(int), te[lab].values.astype(int)
        for fs_name, fs in FEATURE_SETS.items():
            Xtr, Xte = tr[fs].values.astype(float), te[fs].values.astype(float)
            mods = make_models(a.seed)
            if len(fs) == 1:
                mods = {k: v for k, v in mods.items() if k in ("LogisticRegression", "Đoán lớp đa số")}
            for name, mdl in mods.items():
                aucs, oof = cv_oof(mdl, Xtr, ytr, a.reps, a.seed)
                n_fits += 5 * a.reps + 1
                thr = youden(ytr, oof) if name != "Đoán lớp đa số" else 0.5
                from sklearn.base import clone
                fit = clone(mdl).fit(Xtr, ytr)
                p = fit.predict_proba(Xte)[:, 1]
                mt = metrics(yte, p, thr)
                lo, hi = boot_ci_auc(yte, p, n=a.n_boot, seed=a.seed) if name != "Đoán lớp đa số" else (np.nan, np.nan)
                pp = perm_p_auc(yte, p, n=a.n_perm, seed=a.seed) if name != "Đoán lớp đa số" else np.nan
                cs, ci = calibration(yte, p) if name != "Đoán lớp đa số" else (np.nan, np.nan)
                rows.append(dict(nhan=lab, bo_bien=fs_name, mo_hinh=name, n_hoc=len(ytr), su_kien_hoc=int(ytr.sum()),
                                 n_kiem_tra=len(yte), su_kien_kiem_tra=int(yte.sum()),
                                 cv_auc_mean=aucs.mean(), cv_auc_sd=aucs.std(), test_ci_lo=lo, test_ci_hi=hi,
                                 test_perm_p=pp, calib_slope=cs, calib_intercept=ci, **{f"test_{k}": v for k, v in mt.items()}))
                preds.append(pd.DataFrame(dict(nhan=lab, bo_bien=fs_name, mo_hinh=name, id=te["id"].values, y=yte, p=p)))
        print(f"{lab}: xong ({time.time() - t0:.0f}s)", flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(out / "cibmtr_models.csv", index=False)
    pd.concat(preds).to_csv(out / "cibmtr_test_predictions.csv", index=False)

    # chọn mô hình cho CRS >=3 chỉ theo AUC kiểm định chéo trên tập học (không nhìn tập kiểm tra)
    r3 = R[(R.nhan == "crs_ge3") & (R.mo_hinh != "Đoán lớp đa số")]
    best = r3.sort_values("cv_auc_mean", ascending=False).iloc[0]
    best_vin = r3[r3.bo_bien == "Chung với Vin (5 biến)"].sort_values("cv_auc_mean", ascending=False).iloc[0]
    sel = dict(best_overall=best[["bo_bien", "mo_hinh", "cv_auc_mean", "test_auc"]].to_dict(),
               best_vin=best_vin[["bo_bien", "mo_hinh", "cv_auc_mean", "test_auc"]].to_dict())

    # NV5: SHAP chính xác cho mô hình tốt nhất (học trên tập học, giải thích trên tập kiểm tra)
    d = D[D.crs_ge3.notna()].reset_index(drop=True)
    tr, te = d[d.period == "2017-2019"], d[d.period == "2020-2022"]
    shap_rows = []
    for tag, r in [("tốt nhất", best), ("5 biến chung", best_vin)]:
        fs = FEATURE_SETS[r.bo_bien]
        mdl = make_models(a.seed)[r.mo_hinh].fit(tr[fs].values.astype(float), tr.crs_ge3.values.astype(int))
        imp = SimpleImputer(strategy="median").fit(tr[fs].values.astype(float))
        rng = np.random.default_rng(a.seed)
        bg = imp.transform(tr[fs].values.astype(float))[rng.choice(len(tr), a.shap_background, replace=False)]
        Xs = imp.transform(te[fs].values.astype(float))
        phi, base = exact_shapley_batch(lambda Z: mdl.predict_proba(Z)[:, 1], Xs, bg)
        for j, f in enumerate(fs):
            shap_rows.append(dict(mo_hinh=f"{r.mo_hinh} ({tag})", bo_bien=r.bo_bien, bien=f,
                                  ten=cb.LABELS_VI.get(f, f), mean_abs_shap=np.abs(phi[:, j]).mean(),
                                  mean_shap_khi_bien_cao=phi[Xs[:, j] > np.median(Xs[:, j]), j].mean()
                                  if (Xs[:, j] > np.median(Xs[:, j])).any() else np.nan))
    pd.DataFrame(shap_rows).to_csv(out / "cibmtr_shap.csv", index=False)

    # hệ số Logistic (5 biến chung và chỉ lui bệnh) học trên TOÀN BỘ CIBMTR, dùng cho công cụ và áp sang Vin
    coef_rows = []
    for fs_name in ["Chung với Vin (5 biến)", "Chỉ tình trạng lui bệnh"]:
        fs = FEATURE_SETS[fs_name]
        dd = d.dropna(subset=fs)
        X, y = dd[fs].values.astype(float), dd.crs_ge3.values.astype(int)
        rng = np.random.default_rng(a.seed)
        B = []
        for _ in range(a.n_boot):
            i = rng.integers(0, len(y), len(y))
            m = LogisticRegression(C=1e6, max_iter=5000).fit(X[i], y[i])
            B.append(np.r_[m.intercept_, m.coef_[0]])
        m = LogisticRegression(C=1e6, max_iter=5000).fit(X, y)
        est, B = np.r_[m.intercept_, m.coef_[0]], np.array(B)
        for k, f in enumerate(["intercept"] + fs):
            coef_rows.append(dict(bo_bien=fs_name, bien=f, beta=est[k], beta_lo=np.percentile(B[:, k], 2.5),
                                  beta_hi=np.percentile(B[:, k], 97.5), beta_se=B[:, k].std(),
                                  OR=np.exp(est[k]), n=len(y), su_kien=int(y.sum())))
    pd.DataFrame(coef_rows).to_csv(out / "cibmtr_logistic_coefficients.csv", index=False)

    # tỉ lệ CRS >=3 quan sát theo gánh nặng bệnh (để đối chiếu y văn)
    g = d.groupby("burden3").crs_ge3.agg(["sum", "count"]).reset_index()
    g["ti_le"] = g["sum"] / g["count"]
    g.to_csv(out / "cibmtr_crs3_by_burden.csv", index=False)

    # phân tích phụ: thêm liều CAR-T (chỉ BN có liều), kiểm định chéo trên toàn bộ BN có liều
    dd = d[d.dose.notna()]
    sec = []
    for fs_name, fs in [("5 biến chung", cb.VIN_SHARED), ("5 biến chung + liều", cb.VIN_SHARED + ["dose"])]:
        aucs, _ = cv_oof(make_models(a.seed)["LogisticRegression"], dd[fs].values.astype(float),
                         dd.crs_ge3.values.astype(int), a.reps, a.seed)
        n_fits += 5 * a.reps
        sec.append(dict(bo_bien=fs_name, n=len(dd), su_kien=int(dd.crs_ge3.sum()), cv_auc_mean=aucs.mean(), cv_auc_sd=aucs.std()))
    pd.DataFrame(sec).to_csv(out / "cibmtr_dose_secondary.csv", index=False)

    run = dict(seconds=round(time.time() - t0, 1), model_fits=n_fits, reps=a.reps, n_perm=a.n_perm,
               n_boot=a.n_boot, seed=a.seed, shap_background=a.shap_background, selection=sel)
    json.dump(run, open(out / "cibmtr_run_info.json", "w"), indent=1, ensure_ascii=False, default=str)
    print(json.dumps(run, ensure_ascii=False, default=str, indent=1))


if __name__ == "__main__":
    main()
