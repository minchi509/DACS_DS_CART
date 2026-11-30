"""Phân tích khám phá (không dùng AI) -> results/task3/

Chạy:  python scripts/task3_eda.py
"""
import common  # noqa: F401
import pandas as pd
from scipy import stats
from vincart.config import OUT_DIR
from vincart.cleaning import clean
from vincart import eda

out = OUT_DIR / "task3"
fig = out / "figures"
P, L, _ = clean()
t2 = OUT_DIR / "task2" / "figures"
eda.fig_availability(L, P, t2 / "hinh_2_1_so_lan_do.png")
eda.fig_cart_trajectories(L, P, t2 / "hinh_2_2_cart_tung_bn.png")

files = [
    eda.fig_cart_trajectories(L, P, fig / "01_cart_trajectory.png"),
    eda.fig_bcell(L, P, fig / "02_bcell_trajectory.png"),
    eda.fig_il6(L, P, fig / "03_il6_events.png"),
    eda.fig_temp_by_grade(P, fig / "04_temp_by_crs_grade.png"),
    eda.fig_peak_outcome(P, fig / "05_peak_auc_by_outcome.png"),
    eda.fig_late_cart(L, P, fig / "06_cart_d60_d90_d180_by_outcome.png"),
    eda.fig_swimmer(L, P, fig / "07_swimmer_bcell_relapse.png"),
    eda.fig_igg(L, P, fig / "08_igg_trajectory.png"),
    eda.fig_corr(P, fig / "09_spearman_matrix.png"),
    eda.fig_km(P, fig / "10_kaplan_meier.png"),
]
T_all = eda.compare_table(P)
T_all_ALL = eda.compare_table(P, P.diagnosis == "ALL")
T_all.to_csv(out / "compare_CR_vs_RR_all16.csv", index=False, encoding="utf-8-sig")
T_all_ALL.to_csv(out / "compare_CR_vs_relapse_ALL.csv", index=False, encoding="utf-8-sig")
pk = eda.peak_day_table(P)
pk.to_csv(out / "peak_day_counts.csv", encoding="utf-8-sig")
n, m0, m1, p = eda.il6_paired(P)
tab, pf = eda.bcell_recovery_fisher(P)
t = P.dropna(subset=["temp_max"])
r1 = stats.spearmanr(t.temp_max, t.il6_peak)
r2 = stats.spearmanr(t.temp_max, t.cart_peak)
km = eda.km_summary(P)
km.to_csv(out / "km_1year.csv", index=False, encoding="utf-8-sig")
with open(out / "summary.txt", "w", encoding="utf-8") as f:
    f.write("Ngày đạt đỉnh CAR-T (số BN):\n" + pk.to_string() + "\n\n")
    f.write(f"IL-6 trước truyền vs khởi phát CRS (n={n}): trung vị {m0} -> {m1}, Wilcoxon p = {p:.4f}\n")
    f.write(f"Spearman nhiệt độ ~ IL-6 cao nhất: rho = {r1.statistic:.3f}, p = {r1.pvalue:.2g}, n = {len(t)}\n")
    f.write(f"Spearman nhiệt độ ~ đỉnh CAR-T: rho = {r2.statistic:.3f}, p = {r2.pvalue:.2g}, n = {len(t)}\n")
    f.write(f"Hồi phục tế bào B (ALL) x tái phát: \n{tab}\nFisher p = {pf:.3f}\n\n")
    f.write("So sánh lui bệnh bền vững vs tái phát/không đáp ứng (16 BN):\n" + T_all.to_string(index=False) + "\n\n")
    f.write("Chỉ nhóm ALL (5 vs 3):\n" + T_all_ALL.to_string(index=False) + "\n\n")
    f.write("Kaplan-Meier 1 năm:\n" + km.to_string(index=False) + "\n")
print(open(out / "summary.txt", encoding="utf-8").read())
print("\n".join(str(x) for x in files))
