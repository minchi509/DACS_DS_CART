"""Chép các hình tổng hợp (không có số liệu từng bệnh nhân) từ results/ sang figures/ để hiển thị trong README.

Chạy:  python scripts/collect_figures.py   (sau khi đã chạy các bước phân tích)
"""
import shutil

import common  # noqa: F401
from vincart.config import OUT_DIR, ROOT

FIGS = {
    "task4_5/figures/model_comparison_crs_any.png": "crs_model_comparison.png",
    "task4_5/figures/shap_global_LogisticRegression.png": "shap_global_logreg.png",
    "group2/figures/spiral_examples_B_irregular30.png": "spiral_irregular30.png",
    "group2/figures/cart_forecast_mae_full.png": "cart_forecast_mae.png",
    "group2/figures/cart_forecast_gradnorm_full.png": "cart_forecast_gradnorm.png",
    "group2/figures/cart_forecast_mae_extension.png": "cart_forecast_mae_extension.png",
}
dst = ROOT / "figures"
dst.mkdir(exist_ok=True)
for src, name in FIGS.items():
    p = OUT_DIR / src
    if p.exists():
        shutil.copy2(p, dst / name)
        print("đã chép", name)
    else:
        print("thiếu", src, "(hãy chạy bước tương ứng trước)")
