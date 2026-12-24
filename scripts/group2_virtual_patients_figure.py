"""Hình minh họa mô hình động học Stein (2019) và bệnh nhân ảo.

Chạy:  python scripts/group2_virtual_patients_figure.py
Đầu vào: results/task2/cart_cleaned.csv (file đã làm sạch).
Hình chỉ để minh họa nên ước lượng quần thể trên cả 16 BN; trong thí nghiệm dự báo,
quần thể luôn được ước lượng lại chỉ trên 15 BN huấn luyện của từng vòng LOPO.
"""
import common  # noqa: F401
import numpy as np

from odelstm import kinetics as K
from odelstm.cart_forecast import ALL_DAYS, build_dataset
from vincart.config import OUT_DIR
from vincart.plotstyle import C, plt, save, setup

ids, Yall, S, _ = build_dataset(OUT_DIR / "task2" / "cart_cleaned.csv", OUT_DIR / "task2" / "cart_patients.csv")
t = np.array(ALL_DAYS[:8], float)
Y = Yall[:, :8, 0]

pop = K.population(t, list(Y))
tt = np.linspace(1, 90, 300)
rng = np.random.default_rng(0)
V, _ = K.virtual_patients(pop, t, 300, rng)

setup()
fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3), sharey=True)
diag = np.where(S["diag_ALL"].values > 0.5, "ALL", "NHL")
for i in range(len(ids)):
    col = C["blue"] if diag[i] == "ALL" else C["orange"]
    axes[0].plot(t, Y[i], "o", ms=3, color=col, alpha=0.8)
    axes[0].plot(tt, K.log10_curve(pop["thetas"][i], tt), color=col, lw=0.9, alpha=0.8)
axes[0].plot([], [], color=C["blue"], marker="o", ms=3, label="ALL")
axes[0].plot([], [], color=C["orange"], marker="o", ms=3, label="NHL")
axes[0].legend(fontsize=7, loc="lower right")
axes[0].set_title("16 BN thật và đường cong MAP", fontsize=8.5)
for v in V[:60]:
    axes[1].plot(t, v, color=C["gray"], lw=0.6, alpha=0.5)
axes[1].plot(t, np.median(Y, 0), color=C["ink"], lw=1.6, marker="o", ms=3, label="trung vị BN thật")
axes[1].legend(fontsize=7, loc="lower left")
axes[1].set_title("60 trong 300 BN ảo", fontsize=8.5)
for k, (lab, arr, col) in enumerate((("BN thật", Y, C["blue"]), ("BN ảo", V, C["gray"]))):
    q = np.percentile(arr, [10, 50, 90], 0)
    axes[2].fill_between(t + (k - 0.5) * 1.5, q[0], q[2], color=col, alpha=0.25, lw=0)
    axes[2].plot(t + (k - 0.5) * 1.5, q[1], color=col, lw=1.4, marker="o", ms=3, label=f"{lab}: trung vị, 10-90%")
axes[2].legend(fontsize=7, loc="lower left")
axes[2].set_title("Phân bố theo ngày: thật và ảo", fontsize=8.5)
for ax in axes:
    ax.set_xlabel("Ngày sau truyền")
axes[0].set_ylabel("log10 CAR-T (tế bào/µL)")
save(fig, OUT_DIR / "group2" / "figures" / "virtual_patients_stein.png")
print("Tham số quần thể (trung bình log):", dict(zip(K.NAMES, np.round(pop["mu"], 3))), "sigma", round(pop["sigma"], 3))
