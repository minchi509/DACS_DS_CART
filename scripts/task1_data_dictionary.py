"""Từ điển dữ liệu: tạo results/task1/01_Data_Dictionary.xlsx

Chạy:  python scripts/task1_data_dictionary.py
"""
import common  # noqa: F401
from vincart.config import OUT_DIR
from vincart.dictionary import write_xlsx, dictionary_frame

out = OUT_DIR / "task1"
out.mkdir(parents=True, exist_ok=True)
write_xlsx(out / "01_Data_Dictionary.xlsx")
d = dictionary_frame()
d.to_csv(out / "data_dictionary.csv", index=False, encoding="utf-8-sig")
print(f"Đã ghi {len(d)} biến vào {out/'01_Data_Dictionary.xlsx'}")
print(d.groupby("sheet").size().to_string())
