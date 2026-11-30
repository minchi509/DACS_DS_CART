"""Cấu hình chung: đường dẫn, mốc thời gian, danh sách bệnh nhân."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_XLSX = DATA_DIR / "cart_raw.xlsx"          # file Excel gốc (KHÔNG đưa lên GitHub)
OUT_DIR = ROOT / "results"
FIG_DIR = OUT_DIR / "figures"

DATA_LOCK = "2025-05-14"   # ngày khóa số liệu (ô B2 sheet "Hiệu quảSurvival")

# Mốc theo dõi máu ngoại vi theo đề cương (ngày danh nghĩa, cửa sổ cho phép)
PB_TIMEPOINTS = [
    ("Day 3/4", 3, "3-4"), ("Day 7+/-1", 7, "±1"), ("Day 10+/-1", 10, "±1"),
    ("Day 14+/-2", 14, "±2"), ("Day 21+/-2", 21, "±2"), ("Day 30+/-2", 30, "±2"),
    ("Day 60+/-2", 60, "±2"), ("Day 90+/-14", 90, "±14"), ("Day 180+/-14", 180, "±14"),
]

# 16 bệnh nhân trong nhóm phân tích (bài báo [1]); mã BN là mã giả danh đã công bố
ALL_IDS = ["BN01", "BN03", "BN06", "BN07", "BN09", "BN10", "BN12", "BN17"]
NHL_IDS = ["BN05", "BN08", "BN11", "BN13", "BN14", "BN15", "BN16", "BN18"]
PATIENTS = ALL_IDS + NHL_IDS
