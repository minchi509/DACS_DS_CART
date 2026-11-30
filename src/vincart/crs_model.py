"""Dự đoán CRS từ dữ liệu trước truyền và giải thích bằng giá trị Shapley.

Thiết kế chống rò rỉ dữ liệu
----------------------------
- Chỉ dùng thông tin có TRƯỚC khi truyền (ngày 0). Không dùng CAR-T/tế bào B ngày 3, 7 vì
  10/13 ca CRS khởi phát ở ngày 0-1, tức các số đo đó có sau khi CRS đã bắt đầu.
- Không dùng nhiệt độ, IL-6 sau truyền, tocilizumab, corticoid (dấu hiệu / hệ quả của CRS).
- Mọi bước tiền xử lý (điền thiếu, chuẩn hóa) nằm trong Pipeline -> làm lại trong từng fold.

Đánh giá: Leave-One-Out (LOO) cho Accuracy/Precision/Recall/F1/ma trận nhầm lẫn và
Leave-Pair-Out (LPO) cho ROC-AUC (ước lượng AUC ít chệch hơn LOO gộp khi n nhỏ,
Airola et al. 2011). Kiểm định hoán vị nhãn cho AUC.
"""
from __future__ import annotations

from itertools import combinations, product

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

FEATURES = {
    "diag_ALL": "Chẩn đoán ALL (1) / NHL (0)",
    "age": "Tuổi",
    "dose": "Liều CAR-T (10^6/kg)",
    "car_pct": "%CAR+ sản phẩm",
    "vcn": "VCN sản phẩm",
    "log_bcell_pre": "log10 tế bào B trước truyền",
    "log_il6_pre": "log10 IL-6 trước truyền",
    "refractory": "Bệnh kháng trị",
}
LEAKY = {"temp_max": "Nhiệt độ cao nhất", "log_il6_peak": "log10 IL-6 cao nhất",
         "tocilizumab": "Dùng tocilizumab"}


def build_X(P: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame(index=P.index)
    X["diag_ALL"] = (P.diagnosis == "ALL").astype(int)
    X["age"] = P.age.astype(float)
    X["dose"] = P.dose_excel.astype(float)
    X["car_pct"] = P.car_pct.astype(float)
    X["vcn"] = P.vcn.astype(float)
    # 0 (dưới ngưỡng) -> nửa giá trị dương nhỏ nhất đo được, rồi log10
    b = P.bcell_pre_infusion.astype(float)
    b = b.where(b > 0, b[b > 0].min() / 2)
    X["log_bcell_pre"] = np.log10(b)
    il = P.il6_pre.astype(float).where(P.il6_pre_censored == 0, P.il6_pre / 2)   # "<1.5" -> 0.75
    X["log_il6_pre"] = np.log10(il)
    X["refractory"] = P.refractory.astype(int)
    # biến rò rỉ (chỉ để minh họa vì sao KHÔNG được dùng)
    X["temp_max"] = P.temp_max.fillna(37.0)   # BN không CRS không ghi nhiệt độ: coi là không sốt
    X["log_il6_peak"] = np.log10(P.il6_peak.astype(float))
    X["tocilizumab"] = P.tocilizumab.astype(int)
    return X


def _try_xgb():
    try:
        from xgboost import XGBClassifier  # noqa: F401
        return True
    except Exception:
        return False


def models(seed=0, use_xgboost=None):
    if use_xgboost is None:
        use_xgboost = _try_xgb()
    pre = [("impute", SimpleImputer(strategy="median"))]
    m = {
        "LogisticRegression": Pipeline(pre + [("scale", StandardScaler()),
                                              ("clf", LogisticRegression(C=1.0, max_iter=5000))]),
        "DecisionTree": Pipeline(pre + [("clf", DecisionTreeClassifier(max_depth=2, min_samples_leaf=2,
                                                                       random_state=seed))]),
        "RandomForest": Pipeline(pre + [("clf", RandomForestClassifier(
            n_estimators=300, max_depth=3, min_samples_leaf=2, random_state=seed, n_jobs=-1))]),
    }
    if use_xgboost:
        from xgboost import XGBClassifier
        m["XGBoost"] = Pipeline(pre + [("clf", XGBClassifier(
            n_estimators=100, max_depth=2, learning_rate=0.1, subsample=0.8,
            reg_lambda=1.0, random_state=seed, eval_metric="logloss", verbosity=0))])
    else:
        # Thay thế khi máy không cài xgboost: cùng họ thuật toán gradient boosting cây
        m["GradientBoosting(XGBoost-substitute)"] = Pipeline(pre + [("clf", GradientBoostingClassifier(
            n_estimators=100, max_depth=2, learning_rate=0.1, subsample=0.8, random_state=seed))])
    return m


def _fit_predict(model, Xtr, ytr, Xte):
    if len(np.unique(ytr)) < 2:               # fold chỉ còn một lớp -> dự đoán tỉ lệ lớp
        return np.full(len(Xte), float(ytr.mean()))
    mdl = clone(model).fit(Xtr, ytr)
    return mdl.predict_proba(Xte)[:, 1]


def loo_predict(model, X, y):
    p = np.zeros(len(y))
    for i in range(len(y)):
        tr = np.arange(len(y)) != i
        p[i] = _fit_predict(model, X[tr], y[tr], X[i:i + 1])[0]
    return p


def lpo_auc(model, X, y):
    """Leave-pair-out AUC: với mỗi cặp (dương, âm), huấn luyện trên n-2 mẫu còn lại."""
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    wins = 0.0
    for i, j in product(pos, neg):
        tr = np.ones(len(y), bool)
        tr[[i, j]] = False
        s = _fit_predict(model, X[tr], y[tr], X[[i, j]])
        wins += 1.0 if s[0] > s[1] else (0.5 if s[0] == s[1] else 0.0)
    return wins / (len(pos) * len(neg))


def metrics(y, p, thr=0.5):
    yhat = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    return dict(accuracy=accuracy_score(y, yhat), precision=precision_score(y, yhat, zero_division=0),
                recall=recall_score(y, yhat, zero_division=0), f1=f1_score(y, yhat, zero_division=0),
                auc_loo=roc_auc_score(y, p) if len(np.unique(y)) > 1 else np.nan,
                TP=tp, FP=fp, TN=tn, FN=fn)


def evaluate(P, label="crs_any", features=None, seeds=(0,), n_perm=200, rng=0,
             use_xgboost=None):
    X_all = build_X(P)
    feats = list(FEATURES) if features is None else features
    X = X_all[feats].values.astype(float)
    y = P[label].values.astype(int)
    rows, preds = [], {}
    rs = np.random.default_rng(rng)
    # mô hình tham chiếu: luôn dự đoán lớp đa số (ngưỡng 0,5)
    base = np.full(len(y), y.mean())
    r = metrics(y, base)
    r.update(model="Baseline (luôn đoán lớp đa số)", seed="-", auc_lpo=0.5, perm_p=np.nan)
    rows.append(r)
    for name in models(0, use_xgboost):
        for sd in seeds:
            mdl = models(sd, use_xgboost)[name]
            p = loo_predict(mdl, X, y)
            r = metrics(y, p)
            r["auc_lpo"] = lpo_auc(mdl, X, y)
            # kiểm định hoán vị cho AUC (LPO): H0 = đặc trưng không liên quan nhãn
            if n_perm and sd == seeds[0]:
                null = [lpo_auc(mdl, X, rs.permutation(y)) for _ in range(n_perm)]
                r["perm_p"] = (1 + np.sum(np.array(null) >= r["auc_lpo"])) / (n_perm + 1)
            else:
                r["perm_p"] = np.nan
            r.update(model=name, seed=sd)
            rows.append(r)
            preds[(name, sd)] = p
    df = pd.DataFrame(rows)
    cols = ["model", "seed", "accuracy", "precision", "recall", "f1", "auc_loo", "auc_lpo", "perm_p",
            "TP", "FP", "TN", "FN"]
    return df[cols], preds, X, y, feats


# --------------------------------------------------------------- Shapley
def exact_shapley(predict, x, background):
    """Giá trị Shapley chính xác (can thiệp / interventional) cho 1 mẫu x.

    v(S) = E_b[ f(x_S, b_{-S}) ] với b chạy trên tập nền ``background``.
    Duyệt hết 2^m tập con nên chỉ dùng khi m nhỏ (ở đây m = 8 -> 256 tập con).
    Trùng với shap.KernelExplainer / TreeExplainer(feature_perturbation="interventional")
    khi dùng cùng tập nền (đầu ra xác suất).
    """
    from math import factorial
    m = len(x)
    B = np.asarray(background, float)
    subsets = list(product([0, 1], repeat=m))
    cache = {}
    for S in subsets:
        mask = np.array(S, bool)
        Z = B.copy()
        Z[:, mask] = x[mask]
        cache[S] = predict(Z).mean()
    phi = np.zeros(m)
    for j in range(m):
        for S in subsets:
            if S[j]:
                continue
            k = sum(S)
            w = factorial(k) * factorial(m - k - 1) / factorial(m)
            S1 = list(S)
            S1[j] = 1
            phi[j] += w * (cache[tuple(S1)] - cache[S])
    base = cache[tuple([0] * m)]
    return phi, base, cache[tuple([1] * m)]


def shap_all(model, X, y, feats):
    """SHAP cho mô hình huấn luyện trên toàn bộ 16 BN (giải thích mô hình cuối cùng),
    và SHAP ngoài mẫu: mỗi BN được giải thích bởi mô hình LOO không thấy BN đó."""
    full = clone(model).fit(X, y)
    f = lambda Z: full.predict_proba(Z)[:, 1]
    phis, bases, fx = [], [], []
    for i in range(len(X)):
        phi, b, v = exact_shapley(f, X[i], X)
        phis.append(phi)
        bases.append(b)
        fx.append(v)
    S_in = np.array(phis)
    # kiểm tra tính cộng: base + sum(phi) = f(x)
    assert np.allclose(np.array(bases) + S_in.sum(1), np.array(fx), atol=1e-9)
    S_oos = []
    for i in range(len(X)):
        tr = np.arange(len(X)) != i
        if len(np.unique(y[tr])) < 2:
            S_oos.append(np.zeros(len(feats)))
            continue
        mi = clone(model).fit(X[tr], y[tr])
        fi = lambda Z: mi.predict_proba(Z)[:, 1]
        S_oos.append(exact_shapley(fi, X[i], X[tr])[0])
    return S_in, np.array(bases), np.array(fx), np.array(S_oos), full
