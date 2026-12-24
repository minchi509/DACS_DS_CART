"""Vẽ các hình cho những phần mới -> results/figures/

Dùng chung kiểu vẽ với các hình cũ (src/vincart/plotstyle.py) để báo cáo đồng nhất.

Chạy:  python scripts/make_figures_new.py
"""
import common  # noqa: F401

import numpy as np
import pandas as pd

from pccrs.clean import LAB_VI
from vincart import plotstyle as PS
from vincart.config import OUT_DIR

PS.setup()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

FIG = OUT_DIR / "figures"
FIG.mkdir(parents=True, exist_ok=True)
C = PS.C
made = []


def _n(path):
    return pd.read_csv(path) if path.exists() else None


# ============================================================ Hình: chất lượng dữ liệu
def fig_chatluong():
    nv2 = OUT_DIR / "nv2"
    nv4 = OUT_DIR / "nv4_pccrs"
    imp = _n(nv2 / "pccrs_impossible.csv")
    ordt = _n(nv4 / "phu_thuoc_thu_tu.csv")
    adh = _n(nv2 / "sampling_adherence.csv")
    if imp is None or adh is None:
        return

    fig, ax = plt.subplots(1, 3, figsize=(10.6, 3.2))

    # (a) số ô bất khả thi theo biến
    cnt = imp.variable.value_counts().head(7)[::-1]
    ax[0].barh(range(len(cnt)), cnt.values, color=C["orange"], height=0.6)
    ax[0].set_yticks(range(len(cnt)))
    lab = [LAB_VI.get(c, c) for c in cnt.index]
    ax[0].set_yticklabels([l if len(l) < 20 else l[:19] + "." for l in lab])
    ax[0].set_xlabel("Số ô ngoài khoảng khả dĩ về sinh lý")
    ax[0].set_title("(a) Giá trị bất khả thi trong bộ pcCRS", loc="left")
    ax[0].set_xlim(0, cnt.max() * 1.18)
    for i, v in enumerate(cnt.values):
        ax[0].text(v + cnt.max() * 0.02, i, str(v), va="center", fontsize=8, color=C["ink2"])
    ax[0].grid(axis="y", visible=False)

    # (b) phụ thuộc của nhãn vào thứ tự bản ghi
    if ordt is not None and len(ordt):
        import ast
        for _, r in ordt.iterrows():
            kh = r["bien_co_theo_khuc"]
            kh = ast.literal_eval(kh) if isinstance(kh, str) else kh
            col = C["blue"] if ">= 2" in str(r["nhan"]) else C["orange"]
            ax[1].plot(range(1, 11), kh, marker="o", color=col,
                       label=f"{str(r['nhan']).replace('>=', '≥')} (rho = {r['spearman']:.2f})")
        ax[1].set_xlabel("Khúc thứ i trong mười khúc đều nhau của file")
        ax[1].set_ylabel("Số ca trong khúc")
        ax[1].set_title("(b) Nhãn CRS theo thứ tự bản ghi", loc="left")
        ax[1].xaxis.set_major_locator(MaxNLocator(integer=True))
        ax[1].legend(loc="upper left")
        ax[1].margins(y=0.18)

    # (c) tuân thủ lịch lấy mẫu VinCART
    by = adh.groupby("day").co_so_do.agg(["sum", "count"])
    pct = 100 * by["sum"] / by["count"]
    ax[2].bar(range(len(pct)), pct.values, color=C["blue"], width=0.62)
    ax[2].set_xticks(range(len(pct)))
    ax[2].set_xticklabels([f"N{int(d)}" for d in pct.index], fontsize=7.5)
    ax[2].set_ylim(0, 112)
    ax[2].axhline(100, color=C["ink2"], lw=0.8, ls=":")
    ax[2].set_xlabel("Mốc theo dõi theo đề cương (ngày)")
    ax[2].set_ylabel("Phần trăm bệnh nhân có số đo")
    ax[2].set_title("(c) Tuân thủ lịch lấy mẫu của VinCART", loc="left")
    for i, v in enumerate(pct.values):
        if v < 100:
            ax[2].text(i, v + 2.5, f"{v:.0f}", ha="center", fontsize=8, color=C["ink2"])

    fig.tight_layout()
    made.append(PS.save(fig, FIG / "fig_nv2_chatluong.png"))


# ======================================================== Hình: mô tả và khám phá
def fig_mota():
    nv3 = OUT_DIR / "nv3"
    nca_v = _n(nv3 / "nca_vincart.csv")
    nca_s = _n(nv3 / "nca_stanford.csv")
    mem = _n(nv3 / "cum_bien_pccrs.csv")
    traj = _n(nv3 / "cum_duong_dong_hoc.csv")
    if nca_v is None:
        return

    fig, ax = plt.subplots(1, 3, figsize=(10.6, 3.3))

    # (a) đỉnh và ngày đạt đỉnh, VinCART so với Stanford
    sets = [("VinCART", nca_v, C["blue"], "o"), ("Stanford", nca_s, C["orange"], "s")]
    for nm, dd, col, mk in sets:
        if dd is None or not len(dd):
            continue
        x = pd.to_numeric(dd["tmax"], errors="coerce")
        y = pd.to_numeric(dd["cmax"], errors="coerce")
        m = x.notna() & y.notna() & (y > 0)
        ax[0].scatter(x[m], y[m], s=26, color=col, marker=mk, alpha=0.75,
                      label=f"{nm} (n = {int(m.sum())})", edgecolor="none")
    ax[0].set_yscale("log")
    ax[0].set_xlabel("Ngày đạt đỉnh")
    ax[0].set_ylabel("Đỉnh CAR-T (tế bào/µL)")
    ax[0].set_title("(a) Đỉnh động học theo đoàn hệ", loc="left")
    ax[0].legend(loc="lower right")
    ax[0].margins(x=0.08)

    # (b) kích thước các cụm biến theo tương quan
    if mem is not None and len(mem):
        sz = mem.groupby("cum").size()
        ax[1].bar([f"C{int(i)}" for i in sz.index], sz.values, color=C["aqua"], width=0.62)
        ax[1].set_xlabel("Cụm biến theo tương quan hạng")
        ax[1].set_ylabel("Số chỉ số xét nghiệm")
        ax[1].set_title("(b) Phân cụm 37 chỉ số của bộ pcCRS", loc="left")
        ax[1].margins(y=0.2)
        for i, v in enumerate(sz.values):
            ax[1].text(i, v + 0.3, str(v), ha="center", fontsize=8, color=C["ink2"])

    # (c) hình dạng đường động học theo cụm
    if traj is not None and len(traj):
        dcols = [c for c in traj.columns if c.startswith("d") and c[1:].isdigit()]
        days = [int(c[1:]) for c in dcols]
        for k, col in zip(sorted(traj.cum.unique()), [C["blue"], C["orange"], C["aqua"]]):
            s = traj[traj.cum == k]
            ax[2].plot(days, s[dcols].mean().values, marker="o", color=col,
                       label=f"Cụm {int(k)} (n = {len(s)})")
            ax[2].fill_between(days, s[dcols].mean() - s[dcols].std(),
                               s[dcols].mean() + s[dcols].std(), color=col, alpha=0.13,
                               linewidth=0)
        ax[2].axhline(0, color=C["ink2"], lw=0.8, ls=":")
        ax[2].set_xlabel("Ngày sau truyền")
        ax[2].set_ylabel("log10 CAR-T, đã trừ trung bình từng bệnh nhân")
        ax[2].set_title("(c) Ba kiểu hình dạng đường CAR-T", loc="left")
        ax[2].legend(loc="upper right")

    fig.tight_layout()
    made.append(PS.save(fig, FIG / "fig_nv3_mota.png"))


# =========================================================== Hình: mô hình CRS
def fig_crs():
    nv4 = OUT_DIR / "nv4_pccrs"
    cv = _n(nv4 / "cv_results.csv")
    cal = _n(nv4 / "hieu_chuan.csv")
    dca = _n(nv4 / "duong_cong_quyet_dinh.csv")
    if cv is None or not len(cv):
        return

    fig, ax = plt.subplots(1, 3, figsize=(10.6, 3.4))

    # (a) AUC tốt nhất theo nhóm biến và cửa sổ
    sub = cv[cv.nhom_bien != "moc_y_van"]
    best = sub.loc[sub.groupby(["nhan", "cua_so", "nhom_bien"]).auc_cv.idxmax()]
    gmap = {"lam_sang": "Lâm sàng", "xet_nghiem": "Thêm xét nghiệm", "day_du": "Thêm cytokine"}
    cols = {"lam_sang": C["gray"], "xet_nghiem": C["blue"], "day_du": C["aqua"]}
    labels = sorted(best.nhan.unique())
    wins = sorted(best.cua_so.unique())
    pos = 0
    ticks, tlab = [], []
    for nh in labels:
        for w in wins:
            r = best[(best.nhan == nh) & (best.cua_so == w)]
            if not len(r):
                continue
            for off, g in enumerate(["lam_sang", "xet_nghiem", "day_du"]):
                rr = r[r.nhom_bien == g]
                if not len(rr):
                    continue
                rr = rr.iloc[0]
                x = pos + (off - 1) * 0.24
                ax[0].errorbar(x, rr.auc_cv,
                               yerr=[[rr.auc_cv - rr.auc_lo], [rr.auc_hi - rr.auc_cv]],
                               fmt="o", color=cols[g], ms=5, capsize=2.5, lw=1.2)
            ticks.append(pos)
            tlab.append(f"{nh.replace('CRS >= ', 'độ ≥')}\nN0-{w}")
            pos += 1
    ax[0].axhline(0.5, color=C["ink2"], lw=0.8, ls=":")
    ax[0].set_xticks(ticks)
    ax[0].set_xticklabels(tlab, fontsize=7.5)
    ax[0].set_ylabel("Diện tích dưới đường cong ROC")
    ax[0].set_title("(a) Khả năng phân biệt theo nhóm biến", loc="left")
    ax[0].set_ylim(0.35, 1.0)
    for g in ["lam_sang", "xet_nghiem", "day_du"]:
        ax[0].plot([], [], "o", color=cols[g], label=gmap[g])
    ax[0].legend(loc="upper left", ncol=1)

    # (b) hiệu chuẩn
    if cal is not None and len(cal):
        ax[1].axline((0, 0), slope=1, ls=":", color=C["ink2"], lw=0.9)
        ax[1].plot(cal.nguy_co_du_doan, cal.ti_le_quan_sat, marker="o", color=C["blue"])
        hi = float(max(cal.nguy_co_du_doan.max(), cal.ti_le_quan_sat.max())) * 1.12
        ax[1].set_xlabel("Nguy cơ dự đoán trung bình")
        ax[1].set_ylabel("Tỉ lệ biến cố quan sát")
        nbin = int(cal["n"].iloc[0]) if len(cal) else 0
        ax[1].set_title(f"(b) Hiệu chuẩn, {len(cal)} nhóm mỗi nhóm {nbin} bệnh nhân", loc="left")
        ax[1].set_xlim(0, hi)
        ax[1].set_ylim(0, hi)

    # (c) đường cong quyết định
    if dca is not None and len(dca):
        ax[2].plot(dca.nguong, dca.loi_ich_mo_hinh, color=C["blue"], label="Mô hình")
        ax[2].plot(dca.nguong, dca.loi_ich_dieu_tri_tat_ca, color=C["orange"], ls="--",
                   label="Can thiệp cho tất cả")
        ax[2].axhline(0, color=C["ink2"], lw=0.8, ls=":")
        ax[2].set_xlabel("Ngưỡng nguy cơ")
        ax[2].set_ylabel("Lợi ích ròng")
        ax[2].set_title("(c) Đường cong quyết định", loc="left")
        ax[2].legend(loc="lower left")

    fig.tight_layout()
    made.append(PS.save(fig, FIG / "fig_nv4_crs.png"))


# ======================================================= Hình: học chuyển giao
def fig_transfer():
    nv8 = OUT_DIR / "nv8_transfer"
    mae = _n(nv8 / "mae_chuyen_giao.csv")
    kd = _n(nv8 / "kiem_dinh_chuyen_giao.csv")
    if mae is None or not len(mae):
        return

    fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.4))

    modes = ["chỉ VinCART", "tiền huấn luyện + tinh chỉnh", "chỉ dữ liệu ngoài",
             "công thức đơn giản"]
    cmap = {"chỉ VinCART": C["gray"], "tiền huấn luyện + tinh chỉnh": C["blue"],
            "chỉ dữ liệu ngoài": C["aqua"], "công thức đơn giản": C["orange"]}
    d = mae.sort_values("mae")[::-1]
    y = np.arange(len(d))
    ax[0].barh(y, d.mae.values, color=[cmap.get(c, C["gray"]) for c in d.che_do],
               height=0.62)
    ax[0].errorbar(d.mae.values, y, xerr=[d.mae.values - d.ci_lo.values,
                                          d.ci_hi.values - d.mae.values],
                   fmt="none", ecolor=C["ink2"], capsize=2, lw=0.9)
    ax[0].set_yticks(y)
    SHORT = {"chỉ VinCART": "chỉ Vin", "tiền huấn luyện + tinh chỉnh": "chuyển giao",
             "chỉ dữ liệu ngoài": "chỉ ngoài", "công thức đơn giản": ""}
    ax[0].set_yticklabels([f"{m} · {SHORT.get(c, c)}" if SHORT.get(c, c) else f"{m}"
                           for m, c in zip(d.mo_hinh, d.che_do)], fontsize=7.5)
    ax[0].set_xlabel("Sai số tuyệt đối trung bình (log10)")
    ax[0].set_title("(a) Sai số trên VinCART, bỏ một bệnh nhân", loc="left")
    ax[0].grid(axis="y", visible=False)
    ax[0].margins(x=0.12)

    # (b) chênh lệch do tiền huấn luyện
    if kd is not None and len(kd):
        yy = np.arange(len(kd))
        col = [C["blue"] if v < 0 else C["orange"] for v in kd.chenh_lech]
        ax[1].barh(yy, kd.chenh_lech.values, color=col, height=0.55)
        ax[1].axvline(0, color=C["ink2"], lw=0.9)
        ax[1].set_yticks(yy)
        ax[1].set_yticklabels(kd.mo_hinh, fontsize=8)
        ax[1].set_xlabel("Thay đổi sai số khi thêm tiền huấn luyện (log10)")
        ax[1].set_title("(b) Tác dụng của học chuyển giao", loc="left")
        ax[1].grid(axis="y", visible=False)
        span = max(abs(kd.chenh_lech).max(), 1e-3)
        ax[1].set_xlim(-span * 1.75, span * 1.75)
        for i, r in kd.reset_index(drop=True).iterrows():
            off = span * 0.08 if r.chenh_lech >= 0 else -span * 0.08
            ax[1].text(r.chenh_lech + off, i, f"p = {r.get('p_holm', r.p_wilcoxon):.2f}",
                       va="center", ha="left" if r.chenh_lech >= 0 else "right",
                       fontsize=7.5, color=C["ink2"])
        ax[1].text(0.5, -0.32, "Giá trị âm nghĩa là tiền huấn luyện làm giảm sai số",
                   transform=ax[1].transAxes, ha="center", fontsize=7.5, color=C["ink2"])

    fig.tight_layout()
    made.append(PS.save(fig, FIG / "fig_nv8_transfer.png"))


for f in (fig_chatluong, fig_mota, fig_crs, fig_transfer):
    try:
        f()
    except Exception as e:
        print(f"  {f.__name__}: {type(e).__name__}: {e}")

print("Đã vẽ:")
for p in made:
    print(" ", p)
