"""Chạy phân tích lấy VinCART làm trung tâm; ghi kết quả vào results/vin_core/.

    python scripts/vin_core_run.py
"""
from __future__ import annotations

import json
from pathlib import Path

import common  # noqa: F401  (thêm src/ vào sys.path)
import pandas as pd

from vincart import vin_core as vc

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "vin_core"
OUT.mkdir(parents=True, exist_ok=True)
T2 = ROOT / "results" / "task2"


def main():
    P = pd.read_csv(T2 / "cart_patients.csv")
    L = pd.read_csv(T2 / "cart_cleaned.csv")
    summary = {}

    # 1. cửa sổ nguy cơ CRS
    tab, ket_luan = vc.crs_onset_window(P)
    tab.to_csv(OUT / "crs_onset_window.csv", index=False)
    summary["crs_onset"] = dict(bang=tab.to_dict("records"), ket_luan=ket_luan)
    print("=== 1. CỬA SỔ KHỞI PHÁT CRS ===")
    print(tab.to_string(index=False))
    print(ket_luan, "\n")

    # 2. máu ngoại vi so với tủy xương
    agree, detail = vc.pb_vs_bm(L)
    agree.to_csv(OUT / "pb_vs_bm.csv", index=False)
    summary["pb_vs_bm"] = dict(bang=agree.to_dict("records"),
                               theo_ngay={k: v["per_day"] for k, v in detail.items()})
    print("=== 2. MÁU NGOẠI VI (PB) SO VỚI TỦY XƯƠNG (BM) ===")
    print(agree.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    for k, v in detail.items():
        print(f"   {k} theo từng ngày: {v['per_day']}")
    print()

    # 3. giả thuyết nêu trước
    pre = vc.prespecified_tests(P)
    pre.to_csv(OUT / "prespecified_tests.csv", index=False)
    summary["prespecified"] = pre.to_dict("records")
    print("=== 3. GIẢ THUYẾT NÊU TRƯỚC (hiệu chỉnh Holm) ===")
    print(pre[["ma", "bien_X", "bien_Y", "n", "hieu_ung", "p", "p_Holm", "ket_luan"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print()

    # 4. CR so với tái phát, có hiệu chỉnh
    rr = vc.cr_vs_relapse(P)
    rr.to_csv(OUT / "cr_vs_relapse_holm.csv", index=False)
    summary["cr_vs_relapse"] = rr.to_dict("records")
    print("=== 4. LUI BỆNH BỀN SO VỚI TÁI PHÁT (hiệu chỉnh Holm cho 12 so sánh) ===")
    print(rr.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print()

    # 5. cần bao nhiêu bệnh nhân
    ss = vc.sample_size_table()
    ss.to_csv(OUT / "sample_size.csv", index=False)
    summary["sample_size"] = ss.to_dict("records")
    print("=== 5. CẦN BAO NHIÊU BỆNH NHÂN ===")
    print(ss.to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    (OUT / "vin_core_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"\nĐã ghi kết quả vào {OUT}")


if __name__ == "__main__":
    main()
