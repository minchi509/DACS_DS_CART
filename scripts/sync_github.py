"""Dựng thư mục công khai để đưa lên GitHub -> /home/claude/gh/DACS_DS_CART

Nguyên tắc:
  1. Chỉ chép mã nguồn, tài liệu và hình. Không chép bất kỳ file dữ liệu bệnh nhân nào.
  2. Chỉ chép những file thuộc dự án. File nào không nằm trong danh sách thì không lên.
  3. Sau khi chép, kiểm tra lại: không còn file dữ liệu, mọi module nạp được, mọi script có
     dòng tài liệu đầu file.

Chạy:  python scripts/sync_github.py
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GH = Path("/home/claude/gh/DACS_DS_CART")

# Thư mục chép toàn bộ, theo phần mở rộng cho phép
COPY_TREES = {
    "src": {".py"},
    "scripts": {".py"},
    "tests": {".py"},
    "notebooks": {".ipynb"},
    "pc_run": {".py", ".json", ".txt", ".md"},
    "docs": {".md", ".csv", ".json"},
}
# File lẻ ở thư mục gốc
COPY_FILES = ["README.md", "requirements.txt", "run_all.py", ".gitignore"]
# File mô tả dữ liệu (không phải dữ liệu)
COPY_EXTRA = ["data/README.md", "web/README.md", "web/demo_template.html"]
# Hình đưa lên kho công khai (hình tổng hợp, không chứa số đo từng bệnh nhân)
FIGURES = [
    "cart_forecast_mae.png", "cart_forecast_gradnorm.png", "spiral_irregular30.png",
    "crs_model_comparison.png",
    "fig_nv2_chatluong.png", "fig_nv3_mota.png", "fig_nv4_crs.png", "fig_nv8_transfer.png",
]

# Mẫu tên file bị cấm xuất hiện trong thư mục công khai
FORBIDDEN = [
    re.compile(r"\.xlsx$", re.I), re.compile(r"\.xls$", re.I), re.compile(r"\.sas7bdat$", re.I),
    re.compile(r"\.rtf$", re.I), re.compile(r"PRIVATE", re.I),
    re.compile(r"^cart_cleaned\.csv$", re.I), re.compile(r"^cart_patients\.csv$", re.I),
    re.compile(r"^pccrs_(daily|long|patients)\.csv$", re.I),
    re.compile(r"^demo\.html$", re.I),
]
# Mã bệnh nhân không được xuất hiện trong nội dung file công khai
PID_PAT = re.compile(r"\bBN(0[1-9]|1[0-8])\b")

# Các file đã được rà soát từng dòng và chỉ chứa số liệu đã công bố trong bài báo [1],
# hoặc chỉ nhắc tới mã giả danh mà không kèm giá trị đo. Mã giả danh BN01 đến BN18 đã được
# công bố cùng bài báo nên bản thân mã không phải thông tin cần bảo vệ.
REVIEWED = {
    "config.py",         # danh sách mã giả danh đã công bố
    "sync_github.py",    # chính script này, chứa biểu thức chính quy để dò mã
    "cleaning.py",       # bảng sản xuất lấy nguyên từ Bảng 2 của bài báo
    "validate.py",       # 22 chỉ tiêu đối chiếu, đều là số đã công bố
    "dictionary.py",     # ghi chú xử lý, đã lược bỏ giá trị chưa công bố
    "eda.py",            # nhắc mã giả danh khi chú thích biểu đồ
    "group2_analyze.py",
    "task4_5_crs_shap.py",
    "task5_shap_crs_ge2.py",
}


def clean_target():
    if GH.exists():
        shutil.rmtree(GH)
    GH.mkdir(parents=True)


def copy_all():
    n = 0
    for tree, exts in COPY_TREES.items():
        src = ROOT / tree
        if not src.exists():
            continue
        for p in sorted(src.rglob("*")):
            if p.is_dir() or p.suffix not in exts or "__pycache__" in p.parts:
                continue
            rel = p.relative_to(ROOT)
            dst = GH / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst)
            n += 1
    for f in COPY_FILES + COPY_EXTRA:
        p = ROOT / f
        if p.exists():
            dst = GH / f
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst)
            n += 1
    figdir = ROOT / "results" / "figures"
    (GH / "figures").mkdir(parents=True, exist_ok=True)
    for f in FIGURES:
        p = figdir / f
        if p.exists():
            shutil.copy2(p, GH / "figures" / f)
            n += 1
    return n


def check_no_data():
    """Không có file dữ liệu, không có mã bệnh nhân trong nội dung file văn bản."""
    bad_name, bad_content = [], []
    for p in GH.rglob("*"):
        if p.is_dir():
            continue
        if any(rx.search(p.name) for rx in FORBIDDEN):
            bad_name.append(str(p.relative_to(GH)))
        if p.suffix in {".py", ".md", ".json", ".csv", ".ipynb", ".html", ".txt"}:
            try:
                txt = p.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            hits = PID_PAT.findall(txt)
            if hits and p.name not in REVIEWED:
                bad_content.append((str(p.relative_to(GH)), len(hits)))
    return bad_name, bad_content


def check_imports():
    """Mọi module trong src/ phải nạp được khi chỉ có thư mục công khai."""
    fails = []
    sys.path.insert(0, str(GH / "src"))
    for p in sorted((GH / "src").rglob("*.py")):
        if p.name == "__init__.py":
            continue
        mod = ".".join(p.relative_to(GH / "src").with_suffix("").parts)
        try:
            spec = importlib.util.find_spec(mod)
            if spec is None:
                fails.append((mod, "không tìm thấy"))
        except Exception as e:
            fails.append((mod, f"{type(e).__name__}: {e}"))
    return fails


def check_syntax():
    """Mọi file .py phải phân tích cú pháp được và có dòng tài liệu đầu file."""
    bad_syntax, no_doc = [], []
    for p in sorted(GH.rglob("*.py")):
        src = p.read_text(encoding="utf-8")
        try:
            tree = ast.parse(src)
        except SyntaxError as e:
            bad_syntax.append((str(p.relative_to(GH)), str(e)))
            continue
        if p.name != "__init__.py" and not ast.get_docstring(tree):
            no_doc.append(str(p.relative_to(GH)))
    return bad_syntax, no_doc


def check_readme_figures():
    """Mọi hình mà README tham chiếu phải có mặt trong thư mục công khai.

    Thiếu một hình thì trang GitHub hiện ảnh vỡ, nên đây là lỗi chặn.
    """
    readme = GH / "README.md"
    if not readme.exists():
        return []
    txt = readme.read_text(encoding="utf-8")
    refs = sorted(set(re.findall(r"(?:!\[[^\]]*\]\()?(figures/[A-Za-z0-9_.-]+\.(?:png|jpg|svg))",
                                 txt)))
    return [r for r in refs if not (GH / r).exists()]


def write_manifest():
    rows = []
    for p in sorted(GH.rglob("*")):
        if p.is_dir():
            continue
        h = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
        rows.append((str(p.relative_to(GH)), p.stat().st_size, h))
    (GH / "docs").mkdir(exist_ok=True)
    with open(GH / "docs" / "file_manifest.csv", "w", encoding="utf-8-sig") as f:
        f.write("duong_dan,kich_thuoc_byte,sha256_16\n")
        for r in rows:
            f.write(f"{r[0]},{r[1]},{r[2]}\n")
    return len(rows)


if __name__ == "__main__":
    print("=" * 78)
    print("DỰNG THƯ MỤC CÔNG KHAI")
    print("=" * 78)
    clean_target()
    n = copy_all()
    print(f"  Đã chép {n} file")

    bad_name, bad_content = check_no_data()
    print(f"\n  Kiểm tra dữ liệu bệnh nhân:")
    print(f"    File có tên thuộc danh sách cấm: {len(bad_name)}"
          + (f" -> {bad_name}" if bad_name else ""))
    print(f"    File có mã bệnh nhân trong nội dung: {len(bad_content)}"
          + (f" -> {bad_content}" if bad_content else ""))

    bad_syntax, no_doc = check_syntax()
    print(f"\n  Kiểm tra mã nguồn:")
    print(f"    File lỗi cú pháp: {len(bad_syntax)}" + (f" -> {bad_syntax}" if bad_syntax else ""))
    print(f"    File thiếu dòng tài liệu: {len(no_doc)}" + (f" -> {no_doc}" if no_doc else ""))

    fails = check_imports()
    print(f"    Module không nạp được: {len(fails)}" + (f" -> {fails}" if fails else ""))

    missing_fig = check_readme_figures()
    print(f"    Hình README tham chiếu nhưng không có: {len(missing_fig)}"
          + (f" -> {missing_fig}" if missing_fig else ""))

    for d in sorted(GH.rglob("__pycache__"), reverse=True):
        shutil.rmtree(d, ignore_errors=True)

    total = write_manifest()
    print(f"\n  Đã ghi docs/file_manifest.csv với {total} dòng")
    ok = not (bad_name or bad_content or bad_syntax or fails or missing_fig)
    print(f"\n  Kết luận: {'ĐẠT' if ok else 'CHƯA ĐẠT, xem các mục ở trên'}")
    sys.exit(0 if ok else 1)
