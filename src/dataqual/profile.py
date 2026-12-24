"""Hồ sơ chất lượng dữ liệu: thiếu dữ liệu, cơ chế thiếu, ngoại lai, giá trị bị chặn trái.

Các hàm ở đây không phụ thuộc vào nguồn dữ liệu cụ thể, dùng được cho VinCART, pcCRS,
Stanford và CIBMTR.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


# ----------------------------------------------------------------------------- thiếu dữ liệu
def missing_table(wide: pd.DataFrame, cols=None) -> pd.DataFrame:
    """Tỉ lệ thiếu của từng cột, kèm số giá trị khác nhau và khoảng giá trị."""
    cols = list(cols or wide.columns)
    rows = []
    for c in cols:
        v = pd.to_numeric(wide[c], errors="coerce")
        rows.append(dict(
            variable=c, n=len(v), n_missing=int(v.isna().sum()),
            pct_missing=round(100 * v.isna().mean(), 2),
            n_unique=int(v.nunique(dropna=True)),
            q25=v.quantile(0.25), median=v.median(), q75=v.quantile(0.75)))
    return pd.DataFrame(rows).sort_values("pct_missing", ascending=False)


def missing_by_day(daily: pd.DataFrame, value_cols, day_col="day",
                   id_col="patient_id") -> pd.DataFrame:
    """Ma trận tỉ lệ thiếu theo (ngày đo, biến), để vẽ bản đồ thiếu dữ liệu."""
    recs = []
    for day, sub in daily.groupby(day_col):
        for c in value_cols:
            v = pd.to_numeric(sub[c], errors="coerce")
            recs.append(dict(day=day, variable=c, n=len(v),
                             pct_missing=100 * v.isna().mean()))
    return pd.DataFrame(recs)


def sampling_adherence(daily: pd.DataFrame, expected_days, day_col="day",
                       id_col="patient_id") -> pd.DataFrame:
    """Với mỗi bệnh nhân, mốc nào trong lịch dự kiến có số đo và mốc nào không."""
    recs = []
    for pid, sub in daily.groupby(id_col):
        have = set(pd.to_numeric(sub[day_col], errors="coerce").dropna().astype(int))
        for dd in expected_days:
            recs.append(dict(patient_id=pid, day=dd, co_so_do=int(dd in have)))
    return pd.DataFrame(recs)


# ----------------------------------------------------------------- cơ chế thiếu (Little MCAR)
def little_mcar(wide: pd.DataFrame, cols=None, max_pattern=40):
    """Kiểm định Little cho giả thuyết dữ liệu thiếu hoàn toàn ngẫu nhiên.

    Thống kê d^2 = sum_j n_j (xbar_j - muhat)' S_j^{-1} (xbar_j - muhat), trong đó j chạy
    trên các mẫu hình thiếu, muhat và Sigmahat là ước lượng hợp lý cực đại thu được bằng
    thuật toán kỳ vọng cực đại. Bậc tự do bằng tổng số biến quan sát được trên các mẫu hình
    trừ đi số biến.

    Trả về (d2, df, p, n_pattern). Giá trị p nhỏ bác bỏ giả thuyết thiếu hoàn toàn ngẫu nhiên.
    """
    X = wide[list(cols or wide.columns)].apply(pd.to_numeric, errors="coerce")
    X = X.loc[:, X.notna().any()].astype(float)
    n, p = X.shape
    if p < 2:
        return np.nan, 0, np.nan, 0

    R = X.notna()
    key = R.apply(lambda r: "".join("1" if b else "0" for b in r), axis=1)
    patterns = key.value_counts()
    if len(patterns) > max_pattern:
        patterns = patterns.iloc[:max_pattern]

    mu, Sigma = _em_normal(X.values)

    d2, df = 0.0, 0
    for pat, nj in patterns.items():
        idx = np.array([c == "1" for c in pat])
        if idx.sum() == 0:
            continue
        sub = X.values[(key == pat).values][:, idx]
        xbar = np.nanmean(sub, axis=0)
        S = Sigma[np.ix_(idx, idx)]
        diff = xbar - mu[idx]
        try:
            d2 += nj * float(diff @ np.linalg.solve(S, diff))
        except np.linalg.LinAlgError:
            d2 += nj * float(diff @ np.linalg.pinv(S) @ diff)
        df += int(idx.sum())
    df -= p
    if df <= 0:
        return float(d2), int(df), np.nan, int(len(patterns))
    return float(d2), int(df), float(stats.chi2.sf(d2, df)), int(len(patterns))


def _em_normal(X, n_iter=200, tol=1e-6):
    """Ước lượng hợp lý cực đại của trung bình và hiệp phương sai khi có dữ liệu thiếu."""
    n, p = X.shape
    mu = np.nanmean(X, axis=0)
    mu = np.where(np.isfinite(mu), mu, 0.0)
    Sigma = np.cov(np.where(np.isnan(X), mu, X), rowvar=False)
    Sigma = np.atleast_2d(Sigma) + 1e-6 * np.eye(p)
    for _ in range(n_iter):
        T1 = np.zeros(p)
        T2 = np.zeros((p, p))
        for i in range(n):
            o = ~np.isnan(X[i])
            m = ~o
            xi = np.zeros(p)
            xi[o] = X[i, o]
            Ci = np.zeros((p, p))
            if m.any() and o.any():
                Soo = Sigma[np.ix_(o, o)]
                Smo = Sigma[np.ix_(m, o)]
                try:
                    B = np.linalg.solve(Soo, (xi[o] - mu[o]))
                    W = np.linalg.solve(Soo, Smo.T).T
                except np.linalg.LinAlgError:
                    Sinv = np.linalg.pinv(Soo)
                    B = Sinv @ (xi[o] - mu[o])
                    W = Smo @ Sinv
                xi[m] = mu[m] + Smo @ B
                Ci[np.ix_(m, m)] = Sigma[np.ix_(m, m)] - W @ Smo.T
            elif m.all():
                xi = mu.copy()
                Ci = Sigma.copy()
            T1 += xi
            T2 += np.outer(xi, xi) + Ci
        mu_new = T1 / n
        Sigma_new = T2 / n - np.outer(mu_new, mu_new) + 1e-8 * np.eye(p)
        if np.max(np.abs(mu_new - mu)) < tol:
            mu, Sigma = mu_new, Sigma_new
            break
        mu, Sigma = mu_new, Sigma_new
    return mu, Sigma


# ------------------------------------------------------------------------------ ngoại lai
def tukey_outliers(values: pd.Series, log=True, k=3.0):
    """Quy tắc Tukey với hệ số k trên thang log10, trả về mặt nạ ngoại lai và ngưỡng.

    Hệ số 3,0 (thay cho 1,5) chỉ đánh dấu điểm xa hẳn, phù hợp với dữ liệu xét nghiệm có
    phân bố lệch phải. Thang log10 được dùng vì phần lớn chỉ số xét nghiệm có phương sai
    tăng theo giá trị trung bình.
    """
    v = pd.to_numeric(values, errors="coerce")
    x = np.log10(v.where(v > 0)) if log else v
    q1, q3 = x.quantile(0.25), x.quantile(0.75)
    iqr = q3 - q1
    lo, hi = q1 - k * iqr, q3 + k * iqr
    mask = x.notna() & ((x < lo) | (x > hi))
    if log:
        lo, hi = 10 ** lo, 10 ** hi
    return mask, float(lo), float(hi)


def outlier_table(daily: pd.DataFrame, value_cols, log=True, k=3.0,
                  id_col="patient_id", day_col="day") -> pd.DataFrame:
    """Liệt kê mọi ô bị quy tắc Tukey đánh dấu, kèm bệnh nhân và ngày đo."""
    recs = []
    for c in value_cols:
        mask, lo, hi = tukey_outliers(daily[c], log=log, k=k)
        for i in np.where(mask.values)[0]:
            recs.append(dict(patient_id=daily[id_col].iloc[i], day=daily[day_col].iloc[i],
                             variable=c, value=float(pd.to_numeric(daily[c], errors="coerce").iloc[i]),
                             nguong_duoi=lo, nguong_tren=hi))
    return pd.DataFrame(recs)


# ------------------------------------------------------- giá trị bị chặn trái (dưới ngưỡng)
def censoring_summary(daily: pd.DataFrame, value_cols, id_col="patient_id") -> pd.DataFrame:
    """Đếm giá trị bằng 0 và giá trị trùng với giá trị dương nhỏ nhất của từng biến.

    Giá trị 0 của một xét nghiệm định lượng thường là cách ghi của kết quả dưới ngưỡng phát
    hiện, không phải số 0 thật. Bảng này làm rõ mức độ bị chặn trái của từng biến.
    """
    recs = []
    for c in value_cols:
        v = pd.to_numeric(daily[c], errors="coerce")
        pos = v[v > 0]
        floor = float(pos.min()) if len(pos) else np.nan
        recs.append(dict(variable=c, n_quan_sat=int(v.notna().sum()),
                         n_bang_0=int((v == 0).sum()),
                         pct_bang_0=round(100 * (v == 0).mean(), 2),
                         gia_tri_duong_nho_nhat=floor,
                         n_tai_san=int((v == floor).sum()) if np.isfinite(floor) else 0))
    return pd.DataFrame(recs).sort_values("pct_bang_0", ascending=False)


def half_floor_impute(values: pd.Series) -> pd.Series:
    """Thay giá trị 0 bằng một nửa giá trị dương nhỏ nhất, cách xử lý quy ước cho dữ liệu
    bị chặn trái ở ngưỡng phát hiện."""
    v = pd.to_numeric(values, errors="coerce")
    pos = v[v > 0]
    if not len(pos):
        return v
    return v.mask(v == 0, float(pos.min()) / 2.0)
