"""Công cụ mô tả cho phần khám phá: bảng đặc điểm, phân tích không ngăn, cấu trúc tương quan."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform


# --------------------------------------------------------------------- bảng đặc điểm
def baseline_table(df: pd.DataFrame, numeric, categorical, group=None) -> pd.DataFrame:
    """Bảng đặc điểm kiểu lâm sàng: trung vị (tứ phân vị) cho biến liên tục, n (phần trăm)
    cho biến phân loại, kèm giá trị p so sánh giữa các nhóm nếu có.

    Biến liên tục dùng kiểm định Mann-Whitney, biến phân loại dùng kiểm định Fisher chính xác
    khi bảng 2x2 và kiểm định khi bình phương trong các trường hợp còn lại.
    """
    rows = []
    groups = [("Toàn bộ", df)] if group is None else (
        [("Toàn bộ", df)] + [(str(g), sub) for g, sub in df.groupby(group)])

    for c in numeric:
        if c not in df.columns:
            continue
        rec = {"bien": c, "loai": "liên tục"}
        for name, sub in groups:
            v = pd.to_numeric(sub[c], errors="coerce").dropna()
            rec[name] = (f"{v.median():.3g} ({v.quantile(.25):.3g}-{v.quantile(.75):.3g})"
                         if len(v) else "")
            rec[f"n_{name}"] = len(v)
        if group is not None:
            vals = [pd.to_numeric(sub[c], errors="coerce").dropna()
                    for g, sub in df.groupby(group)]
            vals = [v for v in vals if len(v) >= 3]
            rec["p"] = (stats.mannwhitneyu(*vals).pvalue if len(vals) == 2
                        else (stats.kruskal(*vals).pvalue if len(vals) > 2 else np.nan))
        rows.append(rec)

    for c in categorical:
        if c not in df.columns:
            continue
        rec = {"bien": c, "loai": "phân loại"}
        for name, sub in groups:
            v = sub[c].dropna()
            pos = int(pd.to_numeric(v, errors="coerce").fillna(0).astype(float).gt(0).sum())
            rec[name] = f"{pos}/{len(v)} ({100 * pos / max(len(v), 1):.1f}%)"
            rec[f"n_{name}"] = len(v)
        if group is not None:
            tab = pd.crosstab(pd.to_numeric(df[c], errors="coerce") > 0, df[group])
            if tab.shape == (2, 2):
                rec["p"] = stats.fisher_exact(tab.values)[1]
            elif tab.size and min(tab.shape) > 1:
                rec["p"] = stats.chi2_contingency(tab.values)[1]
        rows.append(rec)
    return pd.DataFrame(rows)


# ------------------------------------------------------------ phân tích không ngăn
def nca(day, value, auc_to=28):
    """Phân tích không ngăn cho một đường động học.

    Trả về Cmax, Tmax, AUC từ ngày 0 tới auc_to theo quy tắc hình thang, AUMC, thời gian
    bán rã pha giảm ước lượng bằng hồi quy tuyến tính log10 trên các mốc sau Tmax, và ngày
    đo cuối cùng còn phát hiện được.
    """
    d = np.asarray(day, float)
    v = np.asarray(value, float)
    ok = np.isfinite(d) & np.isfinite(v)
    d, v = d[ok], v[ok]
    if len(d) < 2:
        return dict(cmax=np.nan, tmax=np.nan, auc=np.nan, aumc=np.nan,
                    t_half=np.nan, last_day=np.nan, n_point=len(d))
    o = np.argsort(d)
    d, v = d[o], v[o]
    i = int(np.argmax(v))
    sel = d <= auc_to
    auc = float(np.trapezoid(v[sel], d[sel])) if sel.sum() >= 2 else np.nan
    aumc = float(np.trapezoid(v[sel] * d[sel], d[sel])) if sel.sum() >= 2 else np.nan

    t_half = np.nan
    tail = (d >= d[i]) & (v > 0)
    if tail.sum() >= 3:
        sl = np.polyfit(d[tail], np.log10(v[tail]), 1)[0]
        if sl < 0:
            t_half = float(np.log10(2) / (-sl))
    return dict(cmax=float(v[i]), tmax=float(d[i]), auc=auc, aumc=aumc,
                t_half=t_half, last_day=float(d[v > 0].max()) if (v > 0).any() else np.nan,
                n_point=int(len(d)))


def nca_table(long: pd.DataFrame, variable, id_col="patient_id", day_col="day",
              val_col="value", auc_to=28) -> pd.DataFrame:
    """Áp dụng phân tích không ngăn cho từng bệnh nhân."""
    sub = long[long["variable"] == variable]
    rows = []
    for pid, s in sub.groupby(id_col):
        r = nca(s[day_col], s[val_col], auc_to=auc_to)
        r[id_col] = pid
        rows.append(r)
    return pd.DataFrame(rows).set_index(id_col)


# --------------------------------------------------------------- cấu trúc tương quan
def correlation_clusters(wide: pd.DataFrame, cols, method="spearman", n_cluster=6):
    """Ma trận tương quan và phân cụm phân cấp các biến theo khoảng cách 1 trừ trị tuyệt đối
    của hệ số tương quan, dùng liên kết trung bình."""
    X = wide[[c for c in cols if c in wide.columns]].apply(pd.to_numeric, errors="coerce")
    X = X.loc[:, X.notna().sum() >= 10]
    C = X.corr(method=method)
    Dv = (1 - C.abs()).to_numpy(dtype=float, copy=True)
    Dv = 0.5 * (Dv + Dv.T)
    np.fill_diagonal(Dv, 0.0)
    Dv = np.nan_to_num(Dv, nan=1.0)
    Z = hierarchy.linkage(squareform(Dv, checks=False), method="average")
    lab = hierarchy.fcluster(Z, t=n_cluster, criterion="maxclust")
    members = pd.DataFrame({"variable": C.columns, "cum": lab}).sort_values("cum")
    return C, Z, members


def redundancy_pairs(C: pd.DataFrame, rho=0.9) -> pd.DataFrame:
    """Các cặp biến có tương quan tuyệt đối vượt ngưỡng, tức mang gần như cùng thông tin."""
    rows = []
    cols = list(C.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            r = C.iloc[i, j]
            if np.isfinite(r) and abs(r) >= rho:
                rows.append(dict(bien_1=cols[i], bien_2=cols[j], rho=float(r)))
    t = pd.DataFrame(rows, columns=["bien_1", "bien_2", "rho"])
    return t.sort_values("rho", key=lambda s: -s.abs()) if len(t) else t


# ------------------------------------------------- phân cụm hình dạng đường động học
def trajectory_clusters(long: pd.DataFrame, variable, days, n_cluster=3,
                        id_col="patient_id", day_col="day", val_col="value", seed=0):
    """Phân cụm phân cấp hình dạng đường động học sau khi chuẩn hoá mỗi đường về trung bình 0.

    Mỗi bệnh nhân được biểu diễn bằng vector log10 giá trị nội suy tại các mốc trong days, trừ
    đi giá trị trung bình của chính bệnh nhân đó, nên phép phân cụm nhìn vào hình dạng chứ
    không nhìn vào độ lớn.
    """
    sub = long[long["variable"] == variable]
    mat, ids = [], []
    for pid, s in sub.groupby(id_col):
        d = pd.to_numeric(s[day_col], errors="coerce").values
        v = pd.to_numeric(s[val_col], errors="coerce").values
        ok = np.isfinite(d) & np.isfinite(v) & (v > 0)
        if ok.sum() < 4:
            continue
        d, v = d[ok], np.log10(v[ok])
        o = np.argsort(d)
        interp = np.interp(days, d[o], v[o], left=np.nan, right=np.nan)
        if np.isnan(interp).any():
            continue
        mat.append(interp - interp.mean())
        ids.append(pid)
    if len(mat) < n_cluster:
        return pd.DataFrame(), np.array([]), None
    M = np.vstack(mat)
    Z = hierarchy.linkage(M, method="ward")
    lab = hierarchy.fcluster(Z, t=n_cluster, criterion="maxclust")
    return pd.DataFrame(M, index=ids, columns=[f"d{d}" for d in days]), lab, Z


# -------------------------------------------------------------------- cỡ hiệu ứng
def cliffs_delta(a, b):
    """Cỡ hiệu ứng Cliff cho hai mẫu độc lập, kèm khoảng tin cậy bootstrap."""
    a = np.asarray(pd.to_numeric(pd.Series(a), errors="coerce").dropna(), float)
    b = np.asarray(pd.to_numeric(pd.Series(b), errors="coerce").dropna(), float)
    if not len(a) or not len(b):
        return np.nan, (np.nan, np.nan)
    gt = sum((x > b).sum() for x in a)
    lt = sum((x < b).sum() for x in a)
    d = (gt - lt) / (len(a) * len(b))
    rng = np.random.default_rng(0)
    bs = []
    for _ in range(2000):
        aa = rng.choice(a, len(a), replace=True)
        bb = rng.choice(b, len(b), replace=True)
        g = sum((x > bb).sum() for x in aa)
        l = sum((x < bb).sum() for x in aa)
        bs.append((g - l) / (len(aa) * len(bb)))
    return float(d), (float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975)))
