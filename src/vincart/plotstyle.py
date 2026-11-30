"""Kiểu vẽ thống nhất cho mọi hình (matplotlib)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# bảng màu phân loại (thứ tự cố định, kiểm tra mù màu): xanh, cam, xanh ngọc, vàng
C = {"blue": "#257de0", "orange": "#f47230", "aqua": "#00b894", "yellow": "#f2a600",
     "violet": "#6a4ce2", "gray": "#8a8a8a", "ink": "#191919", "ink2": "#666666",
     "grid": "#e6e6e6"}
OUTCOME_COLOR = {"durable_CR": C["blue"], "relapse": C["orange"], "refractory": C["aqua"]}
OUTCOME_LABEL = {"durable_CR": "Lui bệnh bền vững", "relapse": "Tái phát",
                 "refractory": "Không đáp ứng"}
OUTCOME_MARK = {"durable_CR": "o", "relapse": "s", "refractory": "D"}
DIAG_COLOR = {"ALL": C["blue"], "NHL": C["orange"]}


def setup():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10,
        "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.edgecolor": C["ink2"], "axes.labelcolor": C["ink"], "xtick.color": C["ink2"],
        "ytick.color": C["ink2"], "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": C["grid"], "grid.linewidth": 0.6,
        "lines.linewidth": 1.6, "lines.markersize": 4.5, "legend.frameon": False,
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
    })


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path
