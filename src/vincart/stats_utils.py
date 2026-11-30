"""Thống kê cho mẫu nhỏ: kiểm định chính xác, kích thước hiệu ứng, Kaplan-Meier, log-rank."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def mwu(a, b):
    """Mann-Whitney hai phía, p chính xác (không xấp xỉ chuẩn khi n nhỏ).

    Trả về U, p, rank-biserial r = 2U/(n1 n2) - 1 (r>0: nhóm a lớn hơn)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if len(a) == 0 or len(b) == 0:
        return np.nan, np.nan, np.nan, len(a), len(b)
    method = "exact" if len(np.unique(np.r_[a, b])) == len(np.r_[a, b]) else "asymptotic"
    res = stats.mannwhitneyu(a, b, alternative="two-sided", method=method)
    r = 2 * res.statistic / (len(a) * len(b)) - 1
    return res.statistic, res.pvalue, r, len(a), len(b)


def permutation_mwu_p(a, b, n_perm=None, rng=0):
    """p hoán vị chính xác (liệt kê hết) cho thống kê U khi có giá trị trùng nhau."""
    from itertools import combinations
    a, b = np.asarray(a, float), np.asarray(b, float)
    x = np.r_[a, b]
    n1 = len(a)
    rk = stats.rankdata(x)
    obs = abs(rk[:n1].sum() - n1 * (len(x) + 1) / 2)
    cnt = tot = 0
    for idx in combinations(range(len(x)), n1):
        s = abs(rk[list(idx)].sum() - n1 * (len(x) + 1) / 2)
        cnt += s >= obs - 1e-12
        tot += 1
    return cnt / tot


def kaplan_meier(t, e):
    t, e = np.asarray(t, float), np.asarray(e, int)
    order = np.argsort(t)
    t, e = t[order], e[order]
    times, surv, s = [0.0], [1.0], 1.0
    n = len(t)
    for u in np.unique(t[e == 1]):
        at_risk = (t >= u).sum()
        d = ((t == u) & (e == 1)).sum()
        s *= 1 - d / at_risk
        times.append(u)
        surv.append(s)
    return np.array(times), np.array(surv)


def km_at(t, e, when):
    tt, ss = kaplan_meier(t, e)
    return ss[tt <= when][-1]


def greenwood_ci(t, e, when, z=1.96):
    """KTC 95% kiểu log(-log) cho S(when)."""
    t, e = np.asarray(t, float), np.asarray(e, int)
    s, var = 1.0, 0.0
    for u in np.unique(t[(e == 1) & (t <= when)]):
        n = (t >= u).sum()
        d = ((t == u) & (e == 1)).sum()
        s *= 1 - d / n
        if n - d > 0:
            var += d / (n * (n - d))
    if s in (0, 1):
        return s, np.nan, np.nan
    se = np.sqrt(var) / abs(np.log(s))
    lo = s ** np.exp(z * se)
    hi = s ** np.exp(-z * se)
    return s, lo, hi


def logrank(t1, e1, t2, e2):
    t = np.r_[t1, t2]
    e = np.r_[e1, e2]
    g = np.r_[np.zeros(len(t1)), np.ones(len(t2))]
    O = E = V = 0.0
    for u in np.unique(t[e == 1]):
        n = (t >= u).sum()
        n1 = ((t >= u) & (g == 0)).sum()
        d = ((t == u) & (e == 1)).sum()
        d1 = ((t == u) & (e == 1) & (g == 0)).sum()
        O += d1
        E += d * n1 / n
        if n > 1:
            V += d * (n1 / n) * (1 - n1 / n) * (n - d) / (n - 1)
    chi2 = (O - E) ** 2 / V if V > 0 else np.nan
    return chi2, 1 - stats.chi2.cdf(chi2, 1)
