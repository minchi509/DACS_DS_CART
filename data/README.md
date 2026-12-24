# Dữ liệu trong thư mục này

| Thư mục | Nguồn | Chia sẻ được không |
|---|---|---|
| `stanford/` | Good và cs. 2022, Nature Medicine. Giấy phép ODC PDDL | **Được.** Công khai, chia sẻ tự do |
| `cibmtr/` | CIBMTR bộ P-6094 (469 BN ALL dùng tisagenlecleucel) | **KHÔNG.** Xem cảnh báo bên dưới |
| `pccrs/` | Wei và cs. 2023 (Front Immunol) và 2024 (BMC Bioinformatics), dữ liệu bổ sung | **Được.** Dữ liệu bổ sung công khai của bài báo |
| `dcart/` | Nature Communications 2026, dữ liệu nguồn của các hình | **Được.** Dữ liệu nguồn công khai |
| `zuma14/` | Strati và cs. 2026 (Nature Cancer), dữ liệu nguồn của các hình | **Được.** Dữ liệu nguồn công khai |
| `../results/task2/` | VinCART, 16 bệnh nhân | **KHÔNG.** Dữ liệu bệnh viện, chưa công bố |

## Cảnh báo về bộ CIBMTR

Điều khoản bạn đã tick khi tải (bản PDF nằm trong `cibmtr/`) ràng buộc bốn điều:

- Không chia sẻ cho bất kỳ ai khác, không sao chép cho người khác.
- Không ghép dữ liệu này với dữ liệu bệnh nhân khác ở mức từng bệnh nhân.
- Ghi nguồn CIBMTR trong mọi bài báo hay bài trình bày dùng dữ liệu này.
- Xoá dữ liệu khi xong việc.

Nghĩa là: **không gửi nguyên thư mục này cho nhóm, không đẩy lên GitHub.** File `.gitignore` của repo đã chặn sẵn `data/` và `results/`, nhưng nếu bạn nén cả thư mục rồi gửi qua Drive hay Zalo thì `.gitignore` không bảo vệ được. Nhóm chỉ nhận kết quả tổng hợp, có ghi nguồn CIBMTR.

Hai điểm nữa trong điều khoản đáng nhớ:

- Dữ liệu bệnh nhân châu Âu đã bị xoá khỏi bộ công khai, nên bộ này có 469 dòng còn bài báo gốc ghi 471. File `cibmtr/EU_IN2001b_all.rtf` nói rõ có 2 bệnh nhân EU bị loại. Vì vậy **không tái lập được y hệt số liệu đã công bố**.
- Không được bán thông tin suy ra từ dữ liệu nếu chưa có văn bản cho phép của CIBMTR.


## Tên file cần đặt

| Đường dẫn | Nội dung |
|---|---|
| `cart_raw.xlsx` | Excel gốc VinCART, 4 sheet, khoá số liệu 14/05/2025 |
| `stanford/Yescarta-Cohort-Data.csv` | Nhóm khám phá, 32 BN |
| `stanford/Yescarta-Validation-Cohort-Data.csv` | Nhóm kiểm chứng, 36 BN |
| `stanford/Yescarta-qPCR-Results.csv` | Kết quả qPCR, 31 BN |
| `cibmtr/in2001b_all.sas7bdat` | Bộ CIBMTR P-6094 |
| `pccrs/pcCRS_CAR-T.xlsx` | 202 BN B-ALL, 1496 ngày đo |
| `dcart/dcart_source_data.xlsx` | Dữ liệu nguồn các hình của bài dCAR-T |
| `zuma14/zuma14_source_data.xlsx` | Dữ liệu nguồn các hình của ZUMA-14 |

Mã băm SHA-256 của từng file được ghi trong `results/nv2/data_integrity.csv` sau khi chạy
`scripts/nv2_quality.py`, dùng để kiểm chứng rằng bản chạy lại dùng đúng dữ liệu đầu vào.
