"""Hình kiểm tra dữ liệu sạch và phân tích khám phá: biểu đồ + kiểm định."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .plotstyle import C, DIAG_COLOR, OUTCOME_COLOR, OUTCOME_LABEL, OUTCOME_MARK, plt, save, setup
from .stats_utils import greenwood_ci, kaplan_meier, logrank, mwu, permutation_mwu_p

DAYS = [3, 7, 10, 14, 21, 30, 60, 90, 180]


def _legend_outcome(ax, groups):
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=OUTCOME_COLOR[g], marker=OUTCOME_MARK[g], label=OUTCOME_LABEL[g])
         for g in groups]
    ax.figure.legend(handles=h, loc="lower center", ncol=len(h), bbox_to_anchor=(0.5, -0.17))


def _note(fig, text):
    fig.text(0.5, -0.22, text, ha="center", fontsize=7, color=C["ink2"])


def series(L, var, p, nominal=True):
    g = L[(L.variable == var) & (L.patient_id == p)]
    if nominal:
        g = g[g.day_source == "nominal"]
    return g.sort_values("day")


# ---------------------------------------------------------------- hình kiểm tra dữ liệu sạch
def fig_availability(L, P, path):
    """Số bệnh nhân có số đo CAR-T và tế bào B máu ngoại vi ở mỗi mốc."""
    setup()
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    w = 0.38
    x = np.arange(len(DAYS))
    for k, (var, lab, col) in enumerate((("cart_count_PB", "CAR-T", C["blue"]),
                                         ("bcell_count_PB", "Tế bào B", C["orange"]))):
        g = L[(L.variable == var) & (L.day_source == "nominal")]
        n = [g[g.day == d].patient_id.nunique() for d in DAYS]
        b = ax.bar(x + (k - 0.5) * w, n, w * 0.92, color=col, label=lab)
        for xi, ni in zip(x, n):
            if ni < 16:
                ax.text(xi + (k - 0.5) * w, ni + 0.3, str(ni), ha="center", fontsize=7, color=C["ink"])
    ax.set_xticks(x, [f"D{d}" for d in DAYS])
    ax.set_ylim(0, 18)
    ax.set_ylabel("Số bệnh nhân có số đo")
    ax.axhline(16, color=C["ink2"], lw=0.8, ls="--")
    ax.text(len(DAYS) - 0.5, 16.3, "16 BN", ha="right", fontsize=7, color=C["ink2"])
    ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.18))
    ax.grid(axis="x", visible=False)
    return save(fig, path)


def fig_cart_trajectories(L, P, path, color_by="outcome"):
    setup()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    for ax, d in zip(axes, ("ALL", "NHL")):
        for p in P.index[P.diagnosis == d]:
            s = series(L, "cart_count_PB", p)
            g = P.loc[p, "outcome_group"]
            ax.plot(s.day, s.value, color=OUTCOME_COLOR[g], marker=OUTCOME_MARK[g], alpha=0.9, lw=1.2)
            if g != "durable_CR" or p == "BN17":
                ax.annotate(p, (s.day.iloc[-1], s.value.iloc[-1]), xytext=(3, 0),
                            textcoords="offset points", fontsize=6.5, color=C["ink"], va="center")
        ax.axvspan(10, 14, color=C["grid"], alpha=0.6, lw=0)
        ax.set_yscale("log")
        ax.set_xscale("symlog", linthresh=30)
        ax.set_xticks([3, 7, 10, 14, 21, 30, 60, 90, 180], ["3", "7", "10", "14", "21", "30", "60", "90", "180"])
        ax.set_title(f"{d} (n = 8)")
        ax.set_xlabel("Ngày sau truyền")
        ax.set_xlim(2, 260)
    axes[0].set_ylabel("CAR-T máu ngoại vi (tế bào/µL, log)")
    _legend_outcome(axes[1], ["durable_CR", "relapse", "refractory"])
    _note(fig, "Vùng xám: ngày 10-14. Trục hoành tuyến tính đến D30, logarit sau D30.")
    return save(fig, path)


# ---------------------------------------------------------------- phân tích khám phá
def fig_bcell(L, P, path):
    setup()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    floor = 0.02
    for ax, d in zip(axes, ("ALL", "NHL")):
        for p in P.index[P.diagnosis == d]:
            g = L[(L.variable == "bcell_count_PB") & (L.patient_id == p)]
            pre = g[g.timepoint == "Before CAR T infusion"]
            s = g[g.day_source == "nominal"].sort_values("day")
            s = s[s.day > 0]
            x = np.r_[0, s.day.values] if len(pre) else s.day.values
            y = np.r_[pre.value.values, s.value.values] if len(pre) else s.value.values
            y = np.where(y <= 0, floor, y)
            o = P.loc[p, "outcome_group"]
            ax.plot(x, y, color=OUTCOME_COLOR[o], marker=OUTCOME_MARK[o], lw=1.1, alpha=0.9)
            if P.loc[p, "bcell_recovered_by_d180"]:
                ax.annotate(p, (x[-1], y[-1]), xytext=(3, 0), textcoords="offset points",
                            fontsize=6, color=C["ink2"], va="center")
        ax.axhline(50, color=C["ink"], lw=0.9, ls="--")
        ax.text(0.3, 65, "50 tế bào/µL", fontsize=7, color=C["ink"])
        ax.axhline(floor, color=C["ink2"], lw=0.6, ls=":")
        ax.set_yscale("log")
        ax.set_xscale("symlog", linthresh=30)
        ax.set_xticks([0, 3, 7, 14, 30, 60, 90, 180], ["0", "3", "7", "14", "30", "60", "90", "180"])
        ax.set_title(f"{d} (n = 8)")
        ax.set_xlabel("Ngày sau truyền (0 = trước truyền)")
    axes[0].set_ylabel("Tế bào B máu ngoại vi (tế bào/µL, log)")
    _legend_outcome(axes[1], ["durable_CR", "relapse", "refractory"])
    _note(fig, "Giá trị 0 (dưới ngưỡng phát hiện) vẽ ở đường chấm 0,02 tế bào/µL.")
    return save(fig, path)


def fig_il6(L, P, path):
    setup()
    order = ["pre_infusion", "crs_onset", "pre_tocilizumab", "peak", "crs_end"]
    labels = ["Trước\ntruyền", "Khởi phát\nCRS", "Trước\ntocilizumab", "Cao\nnhất", "Hết\nCRS"]
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    g = L[L.variable == "il6"]
    for p in P.index[P.crs_any == 1]:
        s = g[g.patient_id == p].set_index("timepoint")["value"]
        xs = [i for i, k in enumerate(order) if k in s.index]
        ys = [s[k] for k in order if k in s.index]
        col = DIAG_COLOR[P.loc[p, "diagnosis"]]
        ax.plot(xs, ys, color=col, marker="o", lw=1, alpha=0.75)
    med = [g[(g.timepoint == k) & g.patient_id.isin(P.index[P.crs_any == 1])].value.median() for k in order]
    ax.plot(range(5), med, color=C["ink"], lw=2.4, marker="_", ms=16, label="Trung vị")
    ax.set_yscale("log")
    ax.set_xticks(range(5), labels)
    ax.set_ylabel("IL-6 (pg/mL, log)")
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color=DIAG_COLOR["ALL"], marker="o", label="ALL"),
                       Line2D([], [], color=DIAG_COLOR["NHL"], marker="o", label="NHL"),
                       Line2D([], [], color=C["ink"], lw=2.4, label="Trung vị")], loc="upper left")
    ax.set_title("IL-6 tại các sự kiện CRS (13 BN có CRS)")
    return save(fig, path)


def fig_temp_by_grade(P, path):
    setup()
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    t = P.dropna(subset=["temp_max"])
    rng = np.random.default_rng(1)
    for gr in sorted(t.crs_grade.unique()):
        s = t[t.crs_grade == gr]
        x = gr + rng.uniform(-0.08, 0.08, len(s))
        for xi, (p, r) in zip(x, s.iterrows()):
            ax.scatter(xi, r.temp_max, color=DIAG_COLOR[r.diagnosis], s=28, zorder=3,
                       edgecolor="white", lw=0.8)
        ax.hlines(s.temp_max.median(), gr - 0.2, gr + 0.2, color=C["ink"], lw=1.6)
        ax.text(gr, 37.85, f"n = {len(s)}", ha="center", fontsize=7, color=C["ink2"])
    ax.set_xticks([1, 2, 3], ["Mức 1", "Mức 2", "Mức 3"])
    ax.set_ylim(37.7, 40.9)
    ax.set_ylabel("Nhiệt độ cao nhất (°C)")
    ax.set_xlabel("Mức độ CRS (ASTCT)")
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], ls="", marker="o", color=DIAG_COLOR[d], label=d) for d in ("ALL", "NHL")],
              loc="upper left")
    ax.grid(axis="x", visible=False)
    return save(fig, path)


def strip_by_outcome(ax, P, col, log=True, groups=("durable_CR", "rr")):
    rng = np.random.default_rng(3)
    lab = {"durable_CR": "Lui bệnh\nbền vững", "rr": "Tái phát /\nkhông đáp ứng"}
    for i, gname in enumerate(groups):
        s = P[P.rr_group == (0 if gname == "durable_CR" else 1)]
        x = i + rng.uniform(-0.09, 0.09, len(s))
        for xi, (p, r) in zip(x, s.iterrows()):
            ax.scatter(xi, r[col], color=OUTCOME_COLOR[r.outcome_group],
                       marker=OUTCOME_MARK[r.outcome_group], s=30, zorder=3, edgecolor="white", lw=0.6)
            if gname == "rr":
                ax.annotate(p, (xi, r[col]), xytext=(5, 0), textcoords="offset points",
                            fontsize=6, color=C["ink2"], va="center")
        ax.hlines(np.nanmedian(s[col]), i - 0.22, i + 0.22, color=C["ink"], lw=1.6)
    ax.set_xticks([0, 1], [lab[g] for g in groups])
    ax.set_xlim(-0.6, 1.6)
    if log:
        ax.set_yscale("log")
    ax.grid(axis="x", visible=False)


def fig_peak_outcome(P, path):
    setup()
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.0))
    for ax, col, lab in ((axes[0], "cart_peak", "Đỉnh CAR-T (tế bào/µL, log)"),
                         (axes[1], "cart_auc0_30_log", "AUC log10 CAR-T, ngày 3-30")):
        strip_by_outcome(ax, P, col, log=(col == "cart_peak"))
        _, p, r, n1, n2 = mwu(P.loc[P.rr_group == 0, col], P.loc[P.rr_group == 1, col])
        ax.set_title(f"Mann-Whitney p = {p:.2f}, r = {r:+.2f}", fontsize=8)
        ax.set_ylabel(lab)
    return save(fig, path)


def fig_late_cart(L, P, path):
    setup()
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.9), sharey=True)
    for ax, d in zip(axes, (60, 90, 180)):
        col = f"cart_d{d}"
        strip_by_outcome(ax, P, col)
        _, p, r, n1, n2 = mwu(P.loc[P.rr_group == 0, col], P.loc[P.rr_group == 1, col])
        ax.set_title(f"Ngày {d}: n = {n1} vs {n2}, p = {p:.2f}", fontsize=8)
    axes[0].set_ylabel("CAR-T máu ngoại vi (tế bào/µL, log)")
    return save(fig, path)


def fig_swimmer(L, P, path):
    """Biểu đồ bơi: thời gian theo dõi, tình trạng tế bào B, tái phát, tử vong."""
    setup()
    order = P.sort_values(["diagnosis", "followup_days"]).index
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    for i, p in enumerate(order):
        r = P.loc[p]
        ax.barh(i, r.followup_days, color=C["grid"], height=0.6)
        g = L[(L.variable == "bcell_count_PB") & (L.patient_id == p) & (L.day_source == "nominal")]
        for _, m in g[g.day > 0].iterrows():
            ax.scatter(m.day, i, s=14, marker="|" if m.value < 50 else "o",
                       color=C["ink2"] if m.value < 50 else C["aqua"], zorder=3, lw=1.2)
        if not np.isnan(r.relapse_day):
            ax.scatter(r.relapse_day, i, marker="s", s=34, color=C["orange"], zorder=4)
        if r.outcome_group == "refractory":
            ax.scatter(90, i, marker="D", s=30, color=C["aqua"], edgecolor=C["ink"], zorder=4)
        if r.os_event:
            ax.scatter(r.death_day, i, marker="X", s=40, color=C["ink"], zorder=4)
    ax.set_yticks(range(len(order)), [f"{p} ({P.loc[p,'diagnosis']})" for p in order], fontsize=7)
    ax.set_xlabel("Ngày sau truyền")
    ax.axvline(180, color=C["ink2"], lw=0.6, ls=":")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=C["ink2"], marker="|", ls="", label="Tế bào B < 50/µL (bất sản)"),
         Line2D([], [], color=C["aqua"], marker="o", ls="", label="Tế bào B ≥ 50/µL (hồi phục)"),
         Line2D([], [], color=C["orange"], marker="s", ls="", label="Tái phát"),
         Line2D([], [], color=C["aqua"], marker="D", markeredgecolor=C["ink"], ls="", label="Không đáp ứng (D90)"),
         Line2D([], [], color=C["ink"], marker="X", ls="", label="Tử vong")]
    ax.legend(handles=h, loc="lower right", fontsize=7)
    ax.grid(axis="y", visible=False)
    return save(fig, path)


def fig_igg(L, P, path):
    setup()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    g = L[L.variable == "igg"]
    for ax, d in zip(axes, ("ALL", "NHL")):
        for p in P.index[P.diagnosis == d]:
            s = g[g.patient_id == p].sort_values("day")
            o = P.loc[p, "outcome_group"]
            ax.plot(s.day, s.value, color=OUTCOME_COLOR[o], marker=OUTCOME_MARK[o], lw=1.1)
            c = s[s.censored == 1]
            ax.scatter(c.day, c.value, facecolor="white", edgecolor=C["ink"], zorder=4, s=26)
        ax.axhline(400, color=C["ink"], lw=0.9, ls="--")
        ax.text(5, 415, "400 mg/dL (giảm IgG)", fontsize=7)
        ax.set_title(f"{d}")
        ax.set_xlabel("Ngày sau truyền (0 = ban đầu)")
    axes[0].set_ylabel("IgG huyết thanh (mg/dL)")
    _legend_outcome(axes[1], ["durable_CR", "relapse", "refractory"])
    _note(fig, "Điểm rỗng: dưới ngưỡng phát hiện (< 108 mg/dL, vẽ tại ngưỡng).")
    return save(fig, path)


CORR_VARS = [("dose_excel", "Liều"), ("car_pct", "%CAR+"), ("vcn", "VCN"), ("age", "Tuổi"),
             ("bcell_pre_infusion", "Tế bào B trước truyền"), ("cart_peak", "Đỉnh CAR-T"),
             ("cart_auc0_30_log", "AUC CAR-T 3-30"), ("il6_peak", "IL-6 cao nhất"),
             ("temp_max", "Nhiệt độ cao nhất"), ("crs_grade", "Mức CRS")]


def corr_matrix(P):
    cols = [c for c, _ in CORR_VARS]
    n = len(cols)
    R = np.full((n, n), np.nan)
    Pv = np.full((n, n), np.nan)
    N = np.zeros((n, n), int)
    for i in range(n):
        for j in range(n):
            m = P[[cols[i], cols[j]]].dropna()
            N[i, j] = len(m)
            if len(m) > 3:
                r, p = stats.spearmanr(m.iloc[:, 0], m.iloc[:, 1])
                R[i, j], Pv[i, j] = r, p
    return R, Pv, N


def fig_corr(P, path):
    setup()
    R, Pv, N = corr_matrix(P)
    labs = [l for _, l in CORR_VARS]
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("div", ["#c4501a", "#f3f3f3", "#1d5fb0"])
    im = ax.imshow(R, cmap=cmap, vmin=-1, vmax=1)
    for i in range(len(labs)):
        for j in range(len(labs)):
            if i == j:
                continue
            star = "*" if Pv[i, j] < 0.05 else ""
            ax.text(j, i, f"{R[i,j]:.2f}{star}", ha="center", va="center", fontsize=6.5,
                    color="white" if abs(R[i, j]) > 0.6 else C["ink"])
    ax.set_xticks(range(len(labs)), labs, rotation=45, ha="right")
    ax.set_yticks(range(len(labs)), labs)
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.75)
    cb.set_label("Hệ số Spearman ρ")
    fig.text(0.5, -0.12, "* p < 0,05 (chưa hiệu chỉnh đa so sánh). Nhiệt độ chỉ có ở 13 BN có CRS.",
             ha="center", fontsize=7, color=C["ink2"])
    return save(fig, path)


def fig_km(P, path):
    setup()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    for ax, (tcol, ecol, ttl) in zip(axes, (("os_days", "os_event", "Sống còn toàn bộ (OS)"),
                                             ("pfs_days", "pfs_event", "Sống không tiến triển (PFS)"))):
        for d in ("ALL", "NHL"):
            s = P[P.diagnosis == d]
            tt, ss = kaplan_meier(s[tcol], s[ecol])
            x = np.r_[tt, s[tcol].max()]
            y = np.r_[ss, ss[-1]]
            ax.step(x, y, where="post", color=DIAG_COLOR[d], label=d)
            cen = s[s[ecol] == 0][tcol]
            ax.scatter(cen, [ss[tt <= c][-1] for c in cen], marker="|", s=40, color=DIAG_COLOR[d])
        chi, p = logrank(P[P.diagnosis == "ALL"][tcol], P[P.diagnosis == "ALL"][ecol],
                         P[P.diagnosis == "NHL"][tcol], P[P.diagnosis == "NHL"][ecol])
        ax.set_title(f"{ttl}\nlog-rank p = {p:.2f}", fontsize=8)
        ax.set_xlabel("Ngày sau truyền")
        ax.set_ylim(0, 1.05)
    axes[0].set_ylabel("Xác suất")
    axes[0].legend(loc="lower left")
    return save(fig, path)


# ---------------------------------------------------------------- bảng thống kê
COMPARE = [("age", "Tuổi (năm)"), ("dose_excel", "Liều (10^6/kg)"), ("car_pct", "%CAR+ sản phẩm"),
           ("bcell_pre_infusion", "Tế bào B trước truyền (/µL)"), ("cart_peak", "Đỉnh CAR-T (/µL)"),
           ("cart_auc0_30_log", "AUC log10 CAR-T 3-30"), ("cart_d30", "CAR-T D30"),
           ("cart_d60", "CAR-T D60"), ("cart_d90", "CAR-T D90"), ("il6_peak", "IL-6 cao nhất"),
           ("temp_max", "Nhiệt độ cao nhất"), ("crs_grade", "Mức CRS")]


def compare_table(P, subset=None):
    S = P if subset is None else P[subset]
    rows = []
    for c, lab in COMPARE:
        if c not in S.columns:
            continue
        a = S.loc[S.rr_group == 0, c]
        b = S.loc[S.rr_group == 1, c]
        u, p, r, n1, n2 = mwu(a, b)
        pexact = permutation_mwu_p(a.dropna(), b.dropna()) if n1 and n2 else np.nan
        rows.append(dict(bien=lab, nhom_CR=f"{a.median():.3g} ({a.min():.3g}-{a.max():.3g})", n_CR=n1,
                         nhom_RR=f"{b.median():.3g} ({b.min():.3g}-{b.max():.3g})", n_RR=n2,
                         p_MannWhitney=round(pexact, 3), rank_biserial_CR_vs_RR=round(r, 2)))
    return pd.DataFrame(rows)


def peak_day_table(P):
    return P.groupby(["diagnosis", "cart_peak_day"]).size().unstack(fill_value=0)


def il6_paired(P):
    s = P[(P.crs_any == 1)].dropna(subset=["il6_pre", "il6_crs_onset"])
    w = stats.wilcoxon(s.il6_pre, s.il6_crs_onset)
    return len(s), s.il6_pre.median(), s.il6_crs_onset.median(), w.pvalue


def bcell_recovery_fisher(P):
    A = P[P.diagnosis == "ALL"]
    tab = pd.crosstab(A.bcell_recovered_by_d180, A.rr_group)
    return tab, stats.fisher_exact(tab.values)[1] if tab.shape == (2, 2) else np.nan


def km_summary(P):
    out = []
    for d in ("ALL", "NHL"):
        s = P[P.diagnosis == d]
        for tcol, ecol, name in (("os_days", "os_event", "OS"), ("pfs_days", "pfs_event", "PFS")):
            v, lo, hi = greenwood_ci(s[tcol], s[ecol], 365)
            out.append(dict(nhom=d, chi_so=f"{name} 1 năm", uoc_luong=round(v, 3),
                            ktc95=f"{lo:.3f}-{hi:.3f}" if not np.isnan(lo) else "-"))
    return pd.DataFrame(out)
