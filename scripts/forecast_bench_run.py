"""So sánh công bằng các mô hình dự báo CAR-T; ghi vào results/forecast_bench/.

    python scripts/forecast_bench_run.py --pred <file dự đoán>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import common  # noqa: F401
import pandas as pd

from vincart import forecast_bench as fb

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "forecast_bench"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default=str(ROOT / "results/stanford/forecast_transfer_predictions.csv"))
    ap.add_argument("--setting", default="vin_only")
    ap.add_argument("--n_boot", type=int, default=4000)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    pred = pd.read_csv(a.pred)
    print("Các bối cảnh có trong file:", sorted(pred.setting.unique()))

    mae, wide = fb.mae_table(pred, a.setting, a.n_boot)
    mae.to_csv(OUT / f"mae_{a.setting}.csv", index=False)
    print(f"\n=== 1. SAI SỐ TRUNG BÌNH TRÊN {a.setting.upper()} (thang log10, càng nhỏ càng tốt) ===")
    print(mae.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    claims, best_simple = fb.test_paper_claims(wide, a.n_boot)
    claims.to_csv(OUT / "paper_claims.csv", index=False)
    print(f"\n=== 2. KIỂM ĐỊNH HAI DỰ ĐOÁN NÊU TRƯỚC (mô hình đơn giản tốt nhất: {best_simple}) ===")
    print("    chênh lệch dương nghĩa là mô hình a TỆ HƠN mô hình b")
    print(claims.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    comp = fb.complexity_vs_error(mae)
    comp.to_csv(OUT / "complexity.csv", index=False)
    print("\n=== 3. MẠNG NƠ-RON CÓ ĐÁNG CÔNG SỨC KHÔNG ===")
    print(comp.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    ds = fb.data_source_table()
    ds.to_csv(OUT / "data_sources.csv", index=False)
    print("\n=== 4. CÁC NGUỒN DỮ LIỆU ĐÃ XÉT ===")
    for r in ds.itertuples():
        print(f"  [{r.phu_hop:22s}] {r.nguon:32s} {str(r.benh_nhan):>22s} BN · {r.moc_do_moi_bn}")
        print(f"       {r.ly_do}")

    t3 = fb.PAPER_TABLE3
    t3.to_csv(OUT / "paper_table3.csv", index=False)
    print("\n=== 5. BẢNG 3 CỦA CHÍNH BÀI BÁO (sai số bình phương trung bình, bộ DJIA) ===")
    print(t3.to_string(index=False))
    print("    Latent ODE-RNN tốt hơn ở 3/4 độ dài chuỗi; LSTM chỉ thắng khi đầu vào 365 điểm.")

    (OUT / "summary.json").write_text(json.dumps(dict(
        setting=a.setting, mae=mae.to_dict("records"), claims=claims.to_dict("records"),
        best_simple=best_simple, complexity=comp.to_dict("records"),
        data_sources=ds.to_dict("records")), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nĐã ghi vào {OUT}")


if __name__ == "__main__":
    main()
