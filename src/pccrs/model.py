"""Mô hình dự đoán CRS trên bộ pcCRS: định nghĩa mô hình và quy trình đánh giá.

Mọi bước tiền xử lý nằm trong Pipeline nên được học lại trong từng fold. Tập kiểm tra tách
theo thứ tự ghi nhận bệnh nhân và chỉ được chấm điểm một lần.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception:                                            # pragma: no cover
    HAS_XGB = False


def models(seed=0):
    """Sáu mô hình, cùng khung tiền xử lý."""
    pre = lambda: [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
    m = {
        "Hồi quy logistic": Pipeline(pre() + [
            ("clf", LogisticRegression(max_iter=5000, C=1.0))]),
        "Logistic phạt L1": Pipeline(pre() + [
            ("clf", LogisticRegression(max_iter=5000, l1_ratio=1.0, C=0.5, solver="saga"))]),
        "Cây quyết định": Pipeline([("impute", SimpleImputer(strategy="median")), (
            "clf", DecisionTreeClassifier(max_depth=3, min_samples_leaf=10, random_state=seed))]),
        "Rừng ngẫu nhiên": Pipeline([("impute", SimpleImputer(strategy="median")), (
            "clf", RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                          random_state=seed, n_jobs=1))]),
        "Gradient Boosting": Pipeline([("impute", SimpleImputer(strategy="median")), (
            "clf", GradientBoostingClassifier(random_state=seed))]),
    }
    if HAS_XGB:
        m["XGBoost"] = Pipeline([("impute", SimpleImputer(strategy="median")), (
            "clf", XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05,
                                 subsample=0.9, colsample_bytree=0.9, eval_metric="logloss",
                                 random_state=seed, n_jobs=1))])
    return m


def cv_scores(model, X, y, n_split=5, n_repeat=10, seed=0):
    """Kiểm định chéo lặp lại. Trả về (auc_trung_binh, do_lech_chuan, xac_suat_ngoai_fold)."""
    y = np.asarray(y).astype(int)
    rskf = RepeatedStratifiedKFold(n_splits=n_split, n_repeats=n_repeat, random_state=seed)
    aucs, oof = [], np.zeros((n_repeat, len(y)))
    for i, (tr, te) in enumerate(rskf.split(X, y)):
        mdl = clone(model).fit(X.iloc[tr], y[tr])
        p = mdl.predict_proba(X.iloc[te])[:, 1]
        oof[i // n_split, te] = p
        if len(np.unique(y[te])) == 2:
            aucs.append(roc_auc_score(y[te], p))
    return float(np.mean(aucs)), float(np.std(aucs)), oof.mean(axis=0)


def youden_threshold(y, p):
    """Ngưỡng cực đại hoá tổng độ nhạy và độ đặc hiệu, ước lượng từ dự đoán ngoài fold."""
    y = np.asarray(y).astype(int)
    order = np.argsort(-np.asarray(p))
    best, best_t = -1.0, 0.5
    for t in np.unique(np.asarray(p)[order]):
        pred = (np.asarray(p) >= t).astype(int)
        tp = ((pred == 1) & (y == 1)).sum(); fn = ((pred == 0) & (y == 1)).sum()
        tn = ((pred == 0) & (y == 0)).sum(); fp = ((pred == 1) & (y == 0)).sum()
        se = tp / max(tp + fn, 1); sp = tn / max(tn + fp, 1)
        if se + sp - 1 > best:
            best, best_t = se + sp - 1, float(t)
    return best_t


def metrics(y, p, thr):
    y = np.asarray(y).astype(int)
    pred = (np.asarray(p) >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(
        accuracy=accuracy_score(y, pred),
        precision=precision_score(y, pred, zero_division=0),
        recall=recall_score(y, pred, zero_division=0),
        f1=f1_score(y, pred, zero_division=0),
        specificity=tn / max(tn + fp, 1),
        auc=roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan,
        tp=int(tp), fp=int(fp), tn=int(tn), fn=int(fn))


def perm_p(y, p, n=200, seed=0):
    """Giá trị p hoán vị nhãn cho diện tích dưới đường cong."""
    y = np.asarray(y).astype(int)
    obs = roc_auc_score(y, p)
    rng = np.random.default_rng(seed)
    cnt = sum(roc_auc_score(rng.permutation(y), p) >= obs for _ in range(n))
    return float((cnt + 1) / (n + 1))


def boot_ci(y, p, n=1000, seed=0, alpha=0.05):
    """Khoảng tin cậy bootstrap cho diện tích dưới đường cong."""
    y = np.asarray(y).astype(int); p = np.asarray(p)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) == 2:
            vals.append(roc_auc_score(y[idx], p[idx]))
    if not vals:
        return (np.nan, np.nan)
    return (float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2)))


def delong_like_compare(y, p1, p2, n=2000, seed=0):
    """So sánh hai mô hình bằng bootstrap ghép cặp trên cùng bệnh nhân."""
    y = np.asarray(y).astype(int); p1 = np.asarray(p1); p2 = np.asarray(p2)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) == 2:
            diffs.append(roc_auc_score(y[idx], p1[idx]) - roc_auc_score(y[idx], p2[idx]))
    diffs = np.array(diffs)
    if not len(diffs):
        return np.nan, (np.nan, np.nan), np.nan
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return (float(diffs.mean()), (float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))),
            float(min(p, 1.0)))


def order_split(index, frac_train=0.7):
    """Tách theo thứ tự ghi nhận bệnh nhân: phần đầu để huấn luyện, phần sau để kiểm tra.

    Hàm này KHÔNG được dùng cho bộ pcCRS. Khảo sát thứ tự bản ghi cho thấy toàn bộ 45 ca CRS
    mức >= 3 nằm ở phần cuối file, sáu phần mười đầu không có ca nào, tức thứ tự dòng đã mã hoá
    chính nhãn cần dự đoán. Hàm được giữ lại để tài liệu hoá phát hiện này.
    """
    n_tr = int(round(frac_train * len(index)))
    return list(index[:n_tr]), list(index[n_tr:])


def order_dependence(index, y) -> dict:
    """Đo mức độ nhãn phụ thuộc vào thứ tự bản ghi, bằng tương quan hạng Spearman giữa thứ tự
    và nhãn, kèm phân bố biến cố theo mười khúc đều nhau."""
    from scipy import stats as _st
    yy = np.asarray(y).astype(int)
    pos = np.arange(len(yy))
    rho = _st.spearmanr(pos, yy)
    n = len(yy)
    khuc = [int(yy[i * n // 10:(i + 1) * n // 10].sum()) for i in range(10)]
    return dict(spearman=float(rho.statistic), p=float(rho.pvalue), bien_co_theo_khuc=khuc,
                tong_bien_co=int(yy.sum()), n=n)


def stratified_holdout(index, y, frac_train=0.7, seed=0):
    """Tách ngẫu nhiên có phân tầng theo nhãn.

    Đây là cách tách dùng cho bộ pcCRS, vì bộ không có biến thời gian nên không tách theo thời
    gian được, và thứ tự bản ghi đã mã hoá nhãn nên không tách theo thứ tự được.
    """
    from sklearn.model_selection import train_test_split
    idx = np.asarray(list(index))
    yy = np.asarray(y).astype(int)
    tr, te = train_test_split(np.arange(len(idx)), train_size=frac_train,
                              stratify=yy, random_state=seed)
    return list(idx[tr]), list(idx[te])


def calibration_table(y, p, n_bin=5):
    """Bảng hiệu chuẩn: nguy cơ dự đoán trung bình so với tỉ lệ biến cố quan sát."""
    y = np.asarray(y).astype(int); p = np.asarray(p)
    q = pd.qcut(pd.Series(p), n_bin, duplicates="drop", labels=False)
    rows = []
    for b in sorted(pd.unique(q[~pd.isna(q)])):
        m = (q == b).values
        rows.append(dict(nhom=int(b) + 1, n=int(m.sum()), nguy_co_du_doan=float(p[m].mean()),
                         ti_le_quan_sat=float(y[m].mean())))
    return pd.DataFrame(rows)


def decision_curve(y, p, thresholds=None):
    """Đường cong quyết định: lợi ích ròng của mô hình so với điều trị tất cả và không ai."""
    y = np.asarray(y).astype(int); p = np.asarray(p); n = len(y)
    thresholds = thresholds if thresholds is not None else np.arange(0.05, 0.71, 0.05)
    rows = []
    for t in thresholds:
        pred = (p >= t).astype(int)
        tp = ((pred == 1) & (y == 1)).sum(); fp = ((pred == 1) & (y == 0)).sum()
        nb = tp / n - fp / n * (t / (1 - t))
        nb_all = y.mean() - (1 - y.mean()) * (t / (1 - t))
        rows.append(dict(nguong=float(t), loi_ich_mo_hinh=float(nb),
                         loi_ich_dieu_tri_tat_ca=float(nb_all), loi_ich_khong_dieu_tri=0.0))
    return pd.DataFrame(rows)
