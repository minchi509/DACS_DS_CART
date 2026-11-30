"""Thêm thư mục src/ vào đường dẫn để chạy script từ thư mục gốc của repo."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
