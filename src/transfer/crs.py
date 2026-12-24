"""CRS/ICANS: bộ biến Stanford, ánh xạ sang VinCART, mô hình và đánh giá kiểm chứng ngoài."""
from __future__ import annotations

from itertools import product
from math import factorial

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from vincart import crs_model as cm

FULL = ["age", "male", "ecog", "dis_TFL", "dis_PMBCL", "double_expressor", "double_hit", "gcb", "stage",
        "ipi", "prior_lines", "bulky", "prior_sct", "cmv_pos"]
SHARED = ["age", "male", "prior_lines", "bulky", "prior_sct"]
LABELS_VI = {"age": "Tuổi", "male": "Giới nam", "ecog": "ECOG", "dis_TFL": "Lymphoma chuyển dạng (TFL)",
             "dis_PMBCL": "PMBCL", "double_expressor": "Double expressor", "double_hit": "Double hit",
             "gcb": "Nguồn gốc GCB", "stage": "Giai đoạn", "ipi": "IPI", "prior_lines": "Số phác đồ",
             "bulky": "U lớn (bulky)", "prior_sct": "Ghép tế bào gốc trước", "cmv_pos": "CMV dương"}


def models(seed=0):
    """4 mô hình của báo cáo cũ (cùng siêu tham số) + Logistic phạt L1 (Lasso)."""
    m = {k.replace("(XGBoost-substitute)", ""): v for k, v in cm.models(seed, use_xgboost=False).items()}
    m["Lasso-Logistic (L1)"] = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()),
                                         ("clf", LogisticRegression(penalty="l1", C=0.5, solver="liblinear"))])
    return m


def vincart_shared(P):
    """5 biến chung lấy từ bảng bệnh nhân VinCART (cart_patients.csv / vincart.cleaning.clean)."""
    return pd.DataFrame({"age": P.age.astype(float), "male": (P.sex == "Male").astype(float),
                         "prior_lines": P.prior_lines.astype(float), "bulky": P.bulky.astype(float),
                         "prior_sct": P.prior_hsct.astype(float)}, index=P.index)


def evaluate(y, p, thr=0.5):
    y = np.asarray(y).astype(int)
    pred = (np.asarray(p) >= thr).astype(int)
    tp, fp = int(((pred == 1) & (y == 1)).sum()), int(((pred == 1) & (y == 0)).sum())
    tn, fn = int(((pred == 0) & (y == 0)).sum()), int(((pred == 0) & (y == 1)).sum())
    auc = roc_auc_score(y, p) if 0 < y.sum() < len(y) else np.nan
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return dict(auc=auc, accuracy=(tp + tn) / len(y), f1=2 * prec * rec / (prec + rec) if prec + rec else 0.0,
                sensitivity=rec, specificity=tn / (tn + fp) if tn + fp else np.nan, TP=tp, FP=fp, TN=tn, FN=fn)


def perm_p_auc(y, p, n=200, seed=0):
    """p một phía: AUC trên tập kiểm tra với nhãn kiểm tra bị hoán vị (mô hình cố định)."""
    rs = np.random.default_rng(seed)
    a = roc_auc_score(y, p)
    null = np.array([roc_auc_score(rs.permutation(y), p) for _ in range(n)])
    return (1 + (null >= a).sum()) / (n + 1)


def boot_ci_auc(y, p, n=1000, seed=0):
    rs = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    vals = []
    for _ in range(n):
        i = np.r_[rs.choice(pos, len(pos)), rs.choice(neg, len(neg))]
        vals.append(roc_auc_score(y[i], p[i]))
    return np.quantile(vals, [0.025, 0.975])


def exact_shapley_batch(predict, X, background):
    """Giá trị Shapley chính xác (can thiệp), như vincart.crs_model.exact_shapley nhưng gộp mọi tập con
    vào một lần gọi predict cho mỗi mẫu (cần khi số biến = 14, tức 16.384 tập con)."""
    m = X.shape[1]
    B = np.asarray(background, float)
    S = np.array(list(product([0, 1], repeat=m)), bool)            # (2^m, m)
    size = S.sum(1)
    w_of = np.array([factorial(k) * factorial(m - k - 1) / factorial(m) for k in range(m)])
    idx = {tuple(s): i for i, s in enumerate(S.astype(int))}
    flip = np.array([[idx[tuple(np.where(np.arange(m) == j, 1, s))] for j in range(m)] for s in S.astype(int)])
    out = np.zeros((len(X), m))
    base = np.zeros(len(X))
    for r, x in enumerate(np.asarray(X, float)):
        Z = np.repeat(B[None], len(S), 0)                            # (2^m, nb, m)
        Z[:, :, :] = np.where(S[:, None, :], x[None, None, :], Z)
        v = predict(Z.reshape(-1, m)).reshape(len(S), len(B)).mean(1)
        for j in range(m):
            ok = ~S[:, j]
            out[r, j] = (w_of[size[ok]] * (v[flip[ok, j]] - v[ok])).sum()
        base[r] = v[0]
    return out, base
