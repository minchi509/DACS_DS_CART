"""Từ điển dữ liệu (Data Dictionary).

Mỗi biến: tên, ý nghĩa, đơn vị, thời điểm đo, kiểu dữ liệu, nguồn (sheet/cột hoặc bài báo),
vai trò khi dự đoán CRS (được dùng / rò rỉ / kết cục), ghi chú chất lượng.
"""
from __future__ import annotations

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

COLS = ["Variable", "Ý nghĩa", "Đơn vị", "Thời điểm", "Kiểu dữ liệu", "Nguồn",
        "Vai trò khi dự đoán CRS", "Ghi chú chất lượng"]

PRE = "đặc trưng trước truyền (được dùng)"
LEAK = "KHÔNG dùng: dấu hiệu/hệ quả của CRS (rò rỉ)"
OUT = "kết cục / không liên quan CRS"
ID = "định danh / khóa nối"
POST = "KHÔNG dùng: đo sau khởi phát CRS (rò rỉ thời gian)"

GROUPS = {
    "01_ThongTinBN": ("Thông tin bệnh nhân", [
        ("patient_id", "Mã bệnh nhân giả danh (BN01...BN18), dùng chung với bài báo", "-", "-", "categorical (ID)", "Patient info!D; Clinical!C; Survival!C", ID, "Survival và Clinical ghi nhầm BN03 thành BN02 → đã sửa"),
        ("hosp_pid", "Mã hồ sơ bệnh viện (PID), chỉ dùng để nối với sheet CART", "-", "-", "categorical (ID)", "Patient info!C; CART!C", ID, "Thông tin định danh: loại khỏi mọi file kết quả"),
        ("diagnosis", "Chẩn đoán: ALL (bạch cầu cấp dòng lympho B) hoặc NHL (u lympho không Hodgkin dòng B)", "-", "baseline", "binary", "Patient info!F", PRE, "Đầy đủ"),
        ("infusion_date", "Ngày truyền CAR-T (ngày 0)", "date", "D0", "date", "Clinical!J (đối chiếu Survival!H)", ID, "6 ô ở Patient info bị đảo ngày/tháng; chỉ dùng nội bộ để tính số ngày"),
        ("age", "Tuổi tại thời điểm truyền", "năm", "baseline", "numerical", "Patient info!H", PRE, "2 bệnh nhân có tuổi ghi khác nhau giữa hai sheet; chi tiết trong nhật ký làm sạch"),
        ("sex", "Giới tính", "-", "baseline", "binary", "Patient info!I", PRE, "Đầy đủ"),
        ("los_post_infusion_days", "Số ngày nằm viện sau truyền", "ngày", "D0 → ra viện", "numerical", "Clinical!J,K", OUT, "Ra viện là hệ quả của diễn biến lâm sàng"),
    ]),
    "02_KetQua_SongCon": ("Kết quả điều trị và sống còn", [
        ("prior_lines", "Số phác đồ điều trị trước CAR-T", "phác đồ", "baseline", "numerical (discrete)", "Clinical!O; Survival!G", PRE, "1 ô ghi kèm chú thích chữ; trung vị Excel 2,5 so với bài báo 3"),
        ("disease_status", "Tình trạng bệnh trước điều trị: tái phát / kháng trị / tái phát-kháng trị", "-", "baseline", "categorical", "Clinical!P", PRE, "Chuẩn hóa 'relap', 'refact', 'relap/ refac'"),
        ("dose", "Liều CAR-T truyền", "triệu tế bào/kg", "D0", "numerical", "Survival!I (khớp Bảng 2 [1])", PRE, "Khớp 16/16 với bài báo"),
        ("resp_d30", "Đáp ứng ngày 30 (chỉ ALL, tủy xương)", "-", "D30", "categorical", "Survival!J", OUT, "NHL = NA (không áp dụng, không phải thiếu)"),
        ("resp_d90", "Đáp ứng ngày 90 (ALL: tủy; NHL: PET-CT)", "-", "D90", "categorical", "Survival!K", OUT, "Chuẩn hóa CR / relapse / no_response"),
        ("resp_d180", "Đáp ứng ngày 180", "-", "D180", "categorical", "Survival!L", OUT, "Ô BN03 có ký tự lạ '_x0008_'"),
        ("relapse_day", "Ngày tái phát tính từ ngày truyền", "ngày", "follow-up", "numerical (time-to-event)", "Survival!N,O", OUT, "1 bệnh nhân có ngày tái phát khác nhau giữa ba nguồn; chi tiết trong nhật ký làm sạch"),
        ("relapse", "Có tái phát hay không", "yes/no", "follow-up", "binary", "suy ra từ Survival!N", OUT, "3 BN ALL: BN03, BN07, BN12"),
        ("death_day", "Ngày tử vong tính từ ngày truyền", "ngày", "follow-up", "numerical (time-to-event)", "Survival!R", OUT, "1 bệnh nhân có hai ngày tử vong khác nhau giữa ô chữ và ô ngày, giữ ô ngày; 1 bệnh nhân ghi nguyên nhân tử vong dạng chữ"),
        ("os_days / os_event", "Sống còn toàn bộ: thời gian và sự kiện tử vong", "ngày / 0-1", "follow-up", "time-to-event", "Survival!R, B2 (khóa 14/05/2025)", OUT, "Kiểm duyệt tại ngày khóa số liệu"),
        ("pfs_days / pfs_event", "Sống không tiến triển: thời gian và sự kiện", "ngày / 0-1", "follow-up", "time-to-event", "suy ra", OUT, "BN05 không đáp ứng: sự kiện đặt tại D90 (giả định)"),
        ("followup_days", "Thời gian theo dõi đến tử vong hoặc ngày khóa", "ngày", "follow-up", "numerical", "Survival!S (DATEDIF) tính lại", OUT, "Tính lại trong Python, không dùng giá trị công thức"),
        ("mrd", "Bệnh tồn lưu tối thiểu ở tủy (chỉ ALL)", "chưa rõ (tỉ lệ?)", "baseline/D30/D90/D180", "numerical", "Clinical!S-V; Survival!U-X", OUT, "2 ô ghi chữ; 9 ô trống; NHL = không áp dụng"),
        ("bm_blast", "Tỷ lệ tế bào blast trong tủy (chỉ ALL)", "%", "baseline/D30/D90/D180", "numerical", "Clinical!W-Z (tỉ lệ → %)", "baseline được dùng; các mốc sau là kết cục", "BN03/BN07 lệch với bài báo (10%/4% vs 4%/10%)"),
        ("pet_ct_pre / pet_ct_post", "Mô tả PET-CT trước / sau điều trị (chỉ NHL)", "văn bản", "baseline / D90", "text", "Clinical!Q,R", "baseline: dùng gián tiếp (bulky)", "Văn bản tự do, có kích thước khối u"),
        ("bulky", "U lớn (đường kính > 7,5 cm)", "yes/no", "baseline", "binary", "suy ra từ PET-CT (kích thước khối u ghi dạng chữ ở 1 bệnh nhân)", PRE, "Chỉ 1 BN"),
        ("igg_baseline", "IgG huyết thanh ban đầu", "mg/dL", "baseline", "numerical", "Survival!AA", PRE, "Không ghi ngày đo"),
        ("igg", "IgG theo dõi (nhiều lần, có ngày)", "mg/dL", "nhiều thời điểm", "numerical", "Survival!AB (chuỗi 'ngày: giá trị')", OUT, "1 giá trị '<108'; 1 năm ghi '204'; 1 dòng không có số"),
        ("igg_recovery", "Hồi phục IgG (> 700 mg/dL)", "yes/no", "follow-up", "binary", "Survival!AC,AD", OUT, "Chỉ BN14 ghi 'có'"),
    ]),
    "03_LamSang": ("Dữ liệu lâm sàng: CRS, ICANS, IL-6, điều trị", [
        ("crs_grade", "Mức độ hội chứng giải phóng cytokine (ASTCT)", "grade 0-4", "post infusion", "ordinal", "Clinical!AB", "NHÃN (biến đích)", "13/16 có CRS; 1 BN mức 3"),
        ("crs_any / crs_ge2 / crs_ge3", "Nhãn nhị phân suy ra từ crs_grade", "yes/no", "post infusion", "binary", "suy ra", "NHÃN (biến đích)", "≥3 chỉ 1 ca → không huấn luyện được"),
        ("crs_onset_day", "Ngày khởi phát CRS", "ngày", "post infusion", "numerical", "Clinical!AC/AD", LEAK, "10/13 ca khởi phát ngày 0-1"),
        ("crs_duration_days", "Thời gian kéo dài CRS", "ngày", "post infusion", "numerical", "Clinical!AE ('2 ngày' → 2)", LEAK, "Chuỗi chữ → số"),
        ("il6_pre", "IL-6 trước truyền", "pg/mL", "baseline", "numerical", "Clinical!AF", PRE, "4 giá trị '< 1.50' (dưới ngưỡng)"),
        ("il6_crs_onset", "IL-6 khi bắt đầu CRS", "pg/mL", "khởi phát CRS", "numerical", "Clinical!AG", LEAK, "Chỉ có ở BN có CRS"),
        ("il6_pre_toci", "IL-6 trước liều tocilizumab đầu", "pg/mL", "trước toci", "numerical", "Clinical!AH", LEAK, "Chỉ có ở BN dùng toci"),
        ("il6_peak", "IL-6 cao nhất", "pg/mL", "không ghi ngày", "numerical", "Clinical!AI", LEAK, "Không có ngày đo"),
        ("il6_crs_end", "IL-6 khi hết CRS", "pg/mL", "kết thúc CRS", "numerical", "Clinical!AJ", LEAK, "-"),
        ("temp_max", "Nhiệt độ cao nhất", "°C", "post infusion", "numerical", "Clinical!AK", LEAK, "Chỉ có ở 13 BN có CRS; không có nhiệt độ theo ngày"),
        ("icans_grade", "Độc tính thần kinh (ASTCT)", "grade 0-4", "post infusion", "ordinal", "Clinical!AL", OUT, "2 BN mức 1"),
        ("tocilizumab / toci_doses", "Dùng tocilizumab và số liều", "yes/no; liều", "sau CRS", "binary / count", "Clinical!AM,AN", LEAK, "Viết hoa/thường không thống nhất ('Có'/'có')"),
        ("toci_hours_after_crs", "Số giờ từ khởi phát CRS đến liều toci đầu", "giờ", "sau CRS", "numerical", "Clinical!AO", LEAK, "-"),
        ("steroid", "Dùng corticoid (dexamethasone)", "yes/no", "sau CRS", "binary", "Clinical!AR", LEAK, "3 BN"),
    ]),
    "04_CART_TeBaoB": ("Diễn biến CAR-T và tế bào B (máu ngoại vi PB, tủy xương BM)", [
        ("cart_count_PB", "Số lượng tế bào CAR-T trong máu ngoại vi", "cells/µL", "D3/4,7,10,14,21,30,60,90,180", "numerical (time series)", "CART!AC-AL", POST, "143 lần đo; D180 thiếu ở BN07 (tử vong) và BN12 (tái phát)"),
        ("cart_pct_PB", "Tỷ lệ CAR-T trong tế bào T CD3+ máu ngoại vi", "%", "như trên", "numerical", "CART!AM-AV", POST, "-"),
        ("bcell_count_PB", "Số lượng tế bào B CD19+ máu ngoại vi", "cells/µL (gốc cells/mL)", "trước gạn tách, trước truyền, D3 → D180", "numerical", "CART!E-P", "trước truyền: dùng; sau truyền: không", "Đổi đơn vị ÷1000; 25 giá trị 0 = dưới ngưỡng"),
        ("bcell_pct_PB", "Tỷ lệ tế bào B máu ngoại vi", "%", "như trên", "numerical", "CART!Q-AB", "như trên", "47 giá trị 0"),
        ("cart_count_BM / cart_pct_BM", "CAR-T trong tủy xương", "cells/µL; %", "D30, D90, D180", "numerical", "CART!BE-BJ", OUT, "Chủ yếu ALL"),
        ("bcell_count_BM / bcell_pct_BM", "Tế bào B trong tủy xương", "cells/µL; %", "trước gạn tách, D30, D90, D180", "numerical", "CART!AW-BD", OUT, "Đổi đơn vị ÷1000"),
        ("cart_peak / cart_peak_day", "Đỉnh CAR-T máu ngoại vi và ngày đạt đỉnh", "cells/µL; ngày", "D3-D180", "numerical", "suy ra", POST, "Khớp bài báo: ALL 658,9; NHL 1278,2"),
    ]),
    "05_KieuHinhCART": ("Kiểu hình tế bào CAR-T (chỉ có dạng hình trong bài báo)", [
        ("cd4_cd8_ratio_product", "Tỷ lệ CD4:CD8 trong sản phẩm", "tỉ số", "D0", "numerical", "Bài báo [1] Hình 3", "không có số liệu từng BN", "Không có trong Excel"),
        ("cd8_pct_post", "Tỷ lệ CD8+ trong CAR-T sau truyền", "%", "D3-D180", "numerical", "Bài báo [1] Hình 3A-C", "không có số liệu", "Chỉ có trung bình ± SD trên hình"),
        ("tcm_pct", "Tỷ lệ tế bào T nhớ trung tâm", "%", "D3-D180", "numerical", "Bài báo [1] Hình 3D-I", "không có số liệu", "Chuyển sang nhớ hiệu ứng quanh D10-14"),
        ("tem_pct", "Tỷ lệ tế bào T nhớ hiệu ứng", "%", "D3-D180", "numerical", "Bài báo [1] Hình 3D-I", "không có số liệu", "-"),
        ("vcn_pb", "Số bản sao vector CAR trong máu (qPCR)", "copies", "D3-D180", "numerical", "Bài báo [1] Hình 2G-H", "không có số liệu", "-"),
    ]),
    "06_SanXuat": ("Sản xuất và xét nghiệm ban đầu", [
        ("culture_days", "Số ngày nuôi cấy trên CliniMACS Prodigy", "ngày", "sản xuất", "numerical", "Bảng 2 [1]", PRE, "Slide ghi 1 bệnh nhân lệch 1 ngày so với bài báo"),
        ("cd3_pct", "Tỷ lệ tế bào T CD3+ trong sản phẩm", "%", "D0", "numerical", "Bảng 2 [1]", PRE, "Tiêu chuẩn > 70%"),
        ("car_pct", "Tỷ lệ tế bào mang CAR (%CAR+)", "%", "D0", "numerical", "Bảng 2 [1]", PRE, "Tiêu chuẩn > 10%"),
        ("viability_pct", "Tỷ lệ tế bào sống", "%", "D0", "numerical", "Bảng 2 [1]", PRE, "Tiêu chuẩn > 70%"),
        ("endotoxin", "Nội độc tố", "EU/kg", "D0", "numerical (censored)", "Bảng 2 [1]", "không dùng (gần như hằng số)", "15/16 dưới ngưỡng"),
        ("mycoplasma", "Xét nghiệm mycoplasma", "Neg/Pos", "D0", "binary", "Bảng 2 [1]", "không dùng (hằng số)", "16/16 âm tính"),
        ("bacteria_fungi", "Cấy vi khuẩn / nấm", "Neg/Pos", "D0", "binary", "Bảng 2 [1]", "không dùng (hằng số)", "16/16 âm tính"),
        ("vcn", "Số bản sao vector trong mỗi tế bào (VCN)", "copies/cell", "D0", "numerical", "Bảng 2 [1]", PRE, "Tiêu chuẩn < 5"),
        ("potency_pct", "Hiệu lực tiêu diệt tế bào đích NALM6, E:T = 5:1", "%", "D0", "numerical", "Bảng 2 [1]", "không dùng (biên độ rất hẹp)", "99,66-99,99%"),
        ("hemoglobin", "Huyết sắc tố ban đầu", "g/dL", "baseline", "numerical", "Bảng 1 [1] (chỉ trung vị)", "không có số liệu từng BN", "Không có trong Excel"),
        ("wbc", "Bạch cầu ban đầu", "G/L", "baseline", "numerical", "Bảng 1 [1] (chỉ trung vị)", "không có số liệu từng BN", "Không có trong Excel"),
        ("lymphocytes", "Lympho bào ban đầu", "G/L", "baseline", "numerical", "Bảng 1 [1] (chỉ trung vị)", "không có số liệu từng BN", "Không có trong Excel"),
        ("platelets", "Tiểu cầu ban đầu", "G/L", "baseline", "numerical", "Bảng 1 [1] (chỉ trung vị)", "không có số liệu từng BN", "Không có trong Excel"),
        ("bilirubin", "Bilirubin toàn phần", "µmol/L", "baseline", "numerical", "Bảng 1 [1] (chỉ trung vị)", "không có số liệu từng BN", "Không có trong Excel"),
        ("sgot", "Men gan SGOT (AST)", "U/L", "baseline", "numerical", "Bảng 1 [1] (chỉ trung vị)", "không có số liệu từng BN", "Không có trong Excel"),
        ("sgpt", "Men gan SGPT (ALT)", "U/L", "baseline", "numerical", "Bảng 1 [1] (chỉ trung vị)", "không có số liệu từng BN", "Không có trong Excel"),
        ("creatinine", "Creatinine huyết thanh", "µmol/L", "baseline", "numerical", "Bảng 1 [1] (chỉ trung vị)", "không có số liệu từng BN", "Không có trong Excel"),
        ("ldh", "Lactate dehydrogenase (gánh nặng u)", "U/L", "baseline", "numerical", "Bảng 1 [1] (chỉ trung vị)", "không có số liệu từng BN", "Yếu tố dự báo CRS đã biết, nhưng không có"),
        ("comorbidities", "Bệnh kèm: tim mạch, viêm gan B", "yes/no", "baseline", "binary", "Bảng 1 [1] (chỉ số đếm)", "không có số liệu từng BN", "Không có trong Excel"),
        ("cns_involvement", "Thâm nhiễm thần kinh trung ương / ngoài tủy", "yes/no", "baseline", "binary", "Bảng 1 [1]", "không dùng (hằng số)", "Không BN nào"),
    ]),
    "07_Cytokine_ChiPhi": ("Cytokine khác và chi phí (chỉ có trong bài báo)", [
        ("ifn_gamma", "Interferon gamma huyết tương", "pg/mL", "D3,7,14,21,30,60,90,180", "numerical", "Bài báo [1] Hình 4C, S2", "không có số liệu", "Tăng D3-7"),
        ("gm_csf, tnf_alpha, il4, il17a", "Các cytokine khác", "pg/mL", "như trên", "numerical", "Bài báo [1] Hình S2", "không có số liệu", "Không thay đổi"),
        ("crp", "Protein phản ứng C", "mg/L", "-", "numerical", "Đề bài có nhắc", "không có số liệu", "KHÔNG có trong Excel lẫn bài báo"),
        ("cost_manufacturing", "Chi phí sản xuất CAR-T", "USD", "-", "numerical", "Bài báo [1]: 80.000 USD", "-", "Mức cohort"),
        ("cost_total", "Tổng chi phí mỗi bệnh nhân", "USD", "-", "numerical", "Bài báo [1]: 120.000 USD", "-", "Mức cohort"),
    ]),
}


def dictionary_frame() -> pd.DataFrame:
    rows = []
    for sheet, (title, items) in GROUPS.items():
        for it in items:
            rows.append(dict(zip(["sheet", "group"] + COLS, [sheet, title] + list(it))))
    return pd.DataFrame(rows)


def write_xlsx(path):
    wb = Workbook()
    thin = Side(style="thin", color="BFBFBF")
    hfill = PatternFill("solid", fgColor="1F4E78")
    font = Font(name="Arial", size=10)
    widths = [26, 46, 16, 22, 18, 30, 30, 46]
    ws0 = wb.active
    ws0.title = "00_TongQuan"
    ws0["A1"] = "TỪ ĐIỂN DỮ LIỆU VINCART - Data-driven Analysis and AI Prediction for CAR-T Cell Therapy"
    ws0["A1"].font = Font(name="Arial", size=12, bold=True)
    ws0["A2"] = ("Nguồn: file Excel 4 sheet (khóa số liệu 14/05/2025) và bài báo [1] Nguyen et al., "
                 "Mol Ther Oncol 2026, doi:10.1016/j.omton.2026.201156. Số biến mỗi sheet tính bằng công thức.")
    ws0["A2"].font = font
    ws0.append([])
    ws0.append(["Sheet", "Nhóm biến", "Số biến"])
    for c in ws0[4]:
        c.font = Font(name="Arial", size=10, bold=True, color="FFFFFF")
        c.fill = hfill
    r = 5
    for sheet, (title, items) in GROUPS.items():
        ws0.cell(r, 1, sheet).font = font
        ws0.cell(r, 2, title).font = font
        ws0.cell(r, 3, f"=COUNTA('{sheet}'!A:A)-1").font = font
        r += 1
    ws0.cell(r, 2, "Tổng cộng").font = Font(name="Arial", size=10, bold=True)
    ws0.cell(r, 3, f"=SUM(C5:C{r-1})").font = Font(name="Arial", size=10, bold=True)
    r += 2
    legend = [
        ("Vai trò khi dự đoán CRS", ""),
        (PRE, "có trước thời điểm dự đoán (trước truyền) → được dùng làm đặc trưng"),
        (LEAK, "là dấu hiệu chẩn đoán hoặc hệ quả của CRS → đưa vào là 'nhìn trước đáp án'"),
        (POST, "đo ở D3, D7... trong khi 10/13 ca CRS khởi phát ở ngày 0-1"),
        ("NHÃN (biến đích)", "biến cần dự đoán"),
    ]
    for a, b in legend:
        ws0.cell(r, 1, a).font = Font(name="Arial", size=10, bold=(b == ""))
        ws0.cell(r, 2, b).font = font
        r += 1
    ws0.column_dimensions["A"].width = 44
    ws0.column_dimensions["B"].width = 70
    ws0.column_dimensions["C"].width = 10
    for sheet, (title, items) in GROUPS.items():
        ws = wb.create_sheet(sheet)
        ws.append(COLS)
        for c in ws[1]:
            c.font = Font(name="Arial", size=10, bold=True, color="FFFFFF")
            c.fill = hfill
            c.alignment = Alignment(wrap_text=True, vertical="center")
        for it in items:
            ws.append(list(it))
        for row in ws.iter_rows(min_row=2):
            for c in row:
                c.font = font
                c.alignment = Alignment(wrap_text=True, vertical="top")
                c.border = Border(top=thin, bottom=thin, left=thin, right=thin)
        for i, w in enumerate(widths, 1):
            ws.column_dimensions[get_column_letter(i)].width = w
        ws.freeze_panes = "B2"
    wb.save(path)
    return path
