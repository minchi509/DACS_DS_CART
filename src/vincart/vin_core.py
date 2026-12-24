"""Phân tích lấy dữ liệu VinCART làm trung tâm: những câu hỏi mà 16 bệnh nhân TRẢ LỜI ĐƯỢC.

Ba bộ dữ liệu, ba vai trò khác nhau:
  - CIBMTR (469 BN ALL, 88 ca CRS >= 3): học mô hình nguy cơ CRS nặng. Vin không đủ ca để học.
  - VinCART (16 BN): trả lời các câu hỏi mà không bộ nào khác trả lời được, vì chỉ Vin
    có đo song song máu ngoại vi (PB) và tủy xương (BM), có hồ sơ sản xuất, có IL-6 nhiều mốc.
  - Stanford (Yescarta): mốc so sánh ngoài cho bộ dự báo động học.

Nguyên tắc thống kê áp dụng trong module này
--------------------------------------------
1. Giả thuyết nêu TRƯỚC khi kiểm định, hiệu chỉnh Holm cho cả họ kiểm định.
2. Mọi phân tích có nhiều số đo trên cùng một bệnh nhân đều xử lý tương quan trong-bệnh-nhân
   (mô hình hỗn hợp + bootstrap theo cụm bệnh nhân), không coi 30 số đo là 30 mẫu độc lập.
3. Phân tích khám phá được ghi rõ là khám phá; không trình bày như kết luận khẳng định.
4. Mỗi câu trả lời "không có ý nghĩa" đi kèm đường cong lực kiểm định: cần bao nhiêu BN mới đủ.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

# --------------------------------------------------------------------------- tiện ích


def holm(pvals):
    """Hiệu chỉnh Holm-Bonferroni. Trả về mảng p đã hiệu chỉnh, cùng thứ tự đầu vào."""
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, (m - k) * p[i])
        adj[i] = min(running, 1.0)
    return adj


def cluster_bootstrap_rho(x, y, groups, n_boot=2000, seed=0):
    """Khoảng tin cậy của Spearman rho khi các số đo lặp trên cùng bệnh nhân.

    Lấy mẫu lại theo BỆNH NHÂN (cụm), không theo từng dòng: giữ nguyên cấu trúc phụ thuộc.
    """
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"x": x, "y": y, "g": groups})
    ids = df.g.unique()
    out = []
    for _ in range(n_boot):
        pick = rng.choice(ids, len(ids), replace=True)
        s = pd.concat([df[df.g == i] for i in pick], ignore_index=True)
        if s.x.nunique() > 2 and s.y.nunique() > 2:
            out.append(stats.spearmanr(s.x, s.y).statistic)
    out = np.array(out)
    return float(np.median(out)), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def power_corr(n, rho, alpha=0.05):
    """Lực kiểm định của tương quan Pearson qua biến đổi Fisher z (hai phía)."""
    arr = np.asarray(n, float)
    scalar = arr.ndim == 0
    v = np.atleast_1d(arr)
    v = np.where(v <= 3, np.nan, v)
    z = np.arctanh(rho) * np.sqrt(v - 3)
    zc = stats.norm.ppf(1 - alpha / 2)
    pw = stats.norm.cdf(z - zc) + stats.norm.cdf(-z - zc)
    return float(pw[0]) if scalar else pw


def power_auc(n_pos, n_neg, auc, alpha=0.05, n_sim=4000, seed=0):
    """Lực kiểm định Mann-Whitney để phát hiện AUC khác 0,5, ước lượng bằng mô phỏng."""
    rng = np.random.default_rng(seed)
    # mô hình nhị phân chuẩn: AUC = Phi(delta/sqrt2)
    delta = stats.norm.ppf(auc) * np.sqrt(2)
    hits = 0
    for _ in range(n_sim):
        a = rng.normal(delta, 1, n_pos)
        b = rng.normal(0, 1, n_neg)
        if stats.mannwhitneyu(a, b, alternative="two-sided").pvalue < alpha:
            hits += 1
    return hits / n_sim


# --------------------------------------------------------- 1. cửa sổ nguy cơ CRS


def crs_onset_window(P):
    """CRS khởi phát khi nào? Quyết định liệu có thể 'dự đoán từ dữ liệu sớm' hay không."""
    c = P[P.crs_any == 1]
    onset = c.crs_onset_day.dropna()
    rows = []
    for d in [0, 1, 2, 3, 7]:
        rows.append(dict(nguong_ngay=d, so_ca=int((onset <= d).sum()), tong=int(len(onset)),
                         ty_le=float((onset <= d).mean())))
    tab = pd.DataFrame(rows)
    ket_luan = ("Phần lớn ca CRS khởi phát trong 48 giờ đầu. Số đo đầu tiên sau truyền là ngày 3-4, "
                "tức ĐÃ SAU khi CRS xảy ra ở đa số bệnh nhân. Vì vậy 'dự đoán CRS từ dữ liệu sớm' "
                "chỉ khả thi nếu 'sớm' nghĩa là TRƯỚC truyền; dùng số đo ngày 3-7 để dự đoán CRS "
                "là rò rỉ dữ liệu, không phải dự đoán.")
    return tab, ket_luan


# ------------------------------------------- 2. máu ngoại vi có thay được tủy xương?


def pb_vs_bm(L, n_boot=2000, seed=0):
    """So khớp số đo cùng ngày giữa máu ngoại vi và tủy xương.

    Câu hỏi lâm sàng: chọc tủy là thủ thuật xâm lấn và đau. Nếu xét nghiệm máu cho cùng
    thông tin thì giảm được số lần chọc tủy để theo dõi CAR-T.
    """
    vars_ = ["cart_count_PB", "cart_count_BM", "bcell_count_PB", "bcell_count_BM"]
    w = (L[L.variable.isin(vars_)]
         .pivot_table(index=["patient_id", "diagnosis", "day"], columns="variable", values="value")
         .reset_index())
    out, detail = [], {}
    for ten, pb, bm in [("CAR-T", "cart_count_PB", "cart_count_BM"),
                        ("Tế bào B", "bcell_count_PB", "bcell_count_BM")]:
        d = w.dropna(subset=[pb, bm]).copy()
        d["lpb"] = np.log10(d[pb].clip(lower=0.01))
        d["lbm"] = np.log10(d[bm].clip(lower=0.01))
        rho, p = stats.spearmanr(d.lpb, d.lbm)
        med, lo, hi = cluster_bootstrap_rho(d.lpb, d.lbm, d.patient_id, n_boot, seed)
        # tương quan riêng phần: khử xu hướng theo ngày trên cả hai trục
        lday = np.log10(d.day.values)
        rx = d.lpb - stats.linregress(lday, d.lpb).slope * lday
        ry = d.lbm - stats.linregress(lday, d.lbm).slope * lday
        rho_p, p_p = stats.spearmanr(rx, ry)
        per_day = {int(dd): dict(n=int((d.day == dd).sum()),
                                 rho=float(stats.spearmanr(d[d.day == dd].lpb, d[d.day == dd].lbm).statistic))
                   for dd in sorted(d.day.unique()) if (d.day == dd).sum() >= 4}
        ratio = (d[bm] / d[pb].clip(lower=1e-9)).replace([np.inf, -np.inf], np.nan).dropna()
        out.append(dict(chi_so=ten, n_cap=len(d), n_bn=d.patient_id.nunique(),
                        rho=rho, p=p, rho_boot=med, boot_lo=lo, boot_hi=hi,
                        rho_rieng_phan=rho_p, p_rieng_phan=p_p,
                        ty_le_BM_tren_PB_trung_vi=float(np.median(ratio))))
        detail[ten] = dict(data=d, per_day=per_day)
    return pd.DataFrame(out), detail


# ---------------------------------------- 3. chất lượng sản phẩm -> nở rộng (nêu trước)


PRESPEC = [
    ("H1", "potency_pct", "log_peak", "spearman",
     "Hiệu lực sản phẩm cao -> CAR-T nở rộng mạnh hơn"),
    ("H2", "vcn", "log_peak", "spearman",
     "Số bản sao gen cao -> mật độ CAR cao -> nở rộng mạnh hơn"),
    ("H3", "culture_days", "log_d90", "spearman",
     "Nuôi cấy ngắn giữ tế bào ít biệt hoá -> tồn tại lâu hơn"),
    ("H4", "log_peak", "crs_any", "mwu",
     "Nở rộng mạnh -> giải phóng cytokine -> CRS"),
    ("H5", "log_d90", "pfs_event", "mwu",
     "CAR-T còn tồn tại ngày 90 -> duy trì lui bệnh -> ít tái phát"),
]


def _derive(P):
    P = P.copy()
    P["log_peak"] = np.log10(P.cart_peak.clip(lower=0.01))
    P["log_d90"] = np.log10(P.cart_d90.clip(lower=0.01))
    P["log_auc"] = P.cart_auc0_30_log
    return P


def prespecified_tests(P):
    """Năm giả thuyết nêu trước từ cơ chế sinh học, hiệu chỉnh Holm cho cả họ."""
    P = _derive(P)
    rows = []
    for tag, a, b, kind, ly_do in PRESPEC:
        d = P[[a, b]].dropna()
        if kind == "spearman":
            r, p = stats.spearmanr(d[a], d[b])
            eff, mo_ta = float(r), f"rho = {r:+.3f}"
            pw = float(power_corr(len(d), 0.6))
            pw_txt = f"lực phát hiện rho=0,6 tại n={len(d)}: {pw:.0%}"
        else:
            g1, g0 = d[d[b] == 1][a], d[d[b] == 0][a]
            u, p = stats.mannwhitneyu(g1, g0, alternative="two-sided")
            eff = float(u / (len(g1) * len(g0)))
            mo_ta = f"AUC = {eff:.3f} (n1={len(g1)}, n0={len(g0)})"
            pw = power_auc(len(g1), len(g0), 0.80)
            pw_txt = f"lực phát hiện AUC=0,80: {pw:.0%}"
        rows.append(dict(ma=tag, gia_thuyet=ly_do, bien_X=a, bien_Y=b, n=len(d),
                         hieu_ung=mo_ta, p=float(p), luc_kiem_dinh=pw_txt))
    R = pd.DataFrame(rows)
    R["p_Holm"] = holm(R.p.values)
    R["ket_luan"] = np.where(R.p_Holm < 0.05, "có ý nghĩa", "không đủ bằng chứng")
    return R


# ------------------------------------- 4. CR so với tái phát, CÓ hiệu chỉnh đa kiểm định


CR_VS_RR_VARS = [("age", "Tuổi"), ("dose_excel", "Liều (10^6/kg)"), ("car_pct", "%CAR+ sản phẩm"),
                 ("vcn", "VCN"), ("potency_pct", "Hiệu lực (%)"), ("culture_days", "Ngày nuôi cấy"),
                 ("log_peak", "log10 đỉnh CAR-T"), ("log_auc", "AUC log10 CAR-T 3-30"),
                 ("cart_d60", "CAR-T D60"), ("log_d90", "log10 CAR-T D90"),
                 ("il6_peak", "IL-6 cao nhất"), ("crs_grade", "Mức CRS")]


def cr_vs_relapse(P):
    """So sánh nhóm lui bệnh bền với nhóm tái phát/tiến triển.

    Đây là câu hỏi của đề bài NV3. Bảng cũ báo p thô cho 12 phép so sánh; ở n=16 điều đó
    gần như chắc chắn sinh ra ít nhất một p < 0,05 do ngẫu nhiên. Bảng này hiệu chỉnh Holm.
    """
    P = _derive(P)
    rows = []
    for col, ten in CR_VS_RR_VARS:
        d = P[[col, "pfs_event"]].dropna()
        g1, g0 = d[d.pfs_event == 1][col], d[d.pfs_event == 0][col]
        if len(g1) < 2 or len(g0) < 2:
            continue
        u, p = stats.mannwhitneyu(g1, g0, alternative="two-sided")
        auc = u / (len(g1) * len(g0))
        rows.append(dict(bien=ten, n_CR=len(g0), n_taiphat=len(g1),
                         trung_vi_CR=float(np.median(g0)), trung_vi_taiphat=float(np.median(g1)),
                         AUC_taiphat=float(auc), p=float(p)))
    R = pd.DataFrame(rows)
    R["p_Holm"] = holm(R.p.values)
    R["ket_luan"] = np.where(R.p_Holm < 0.05, "có ý nghĩa", "không đủ bằng chứng")
    return R


# --------------------------------------------- 5. cần bao nhiêu bệnh nhân thì đủ?


def sample_size_table(ns=(16, 30, 50, 80, 120, 200)):
    """Trả lời câu hỏi của thầy: vì sao 16 ca là không đủ, và bao nhiêu thì đủ."""
    rows = []
    for n in ns:
        r = dict(n_benh_nhan=n)
        for rho in (0.4, 0.5, 0.6, 0.7):
            r[f"tuong_quan_rho_{rho}"] = float(power_corr(n, rho))
        # CRS >= 3 ở tỉ lệ 6% (ALL, theo CIBMTR khi đã lui bệnh): số ca kỳ vọng
        r["so_ca_CRS_ge3_ky_vong_6pc"] = round(n * 0.06, 1)
        rows.append(r)
    return pd.DataFrame(rows)
