# pc_run: chạy lại CIBMTR, Stanford và kiểm tra VinCART trên máy của bạn

Thư mục này KHÔNG chứa dữ liệu. Bạn tự chép dữ liệu vào đúng chỗ (bước 2). Không đưa `data/` hay `results/` lên GitHub (file `.gitignore` của repo đã chặn sẵn).

## 1. Cài đặt (làm một lần)

Cần Python 3.10 trở lên (đã thử với 3.13).

Windows (PowerShell, mở trong thư mục gốc của repo `DACS_DS_CART`):
```
py -m venv .venv
.venv\Scripts\activate
pip install -r pc_run\requirements.txt
```
macOS / Linux (Terminal):
```
python3 -m venv .venv
source .venv/bin/activate
pip install -r pc_run/requirements.txt
```

## 2. Đặt dữ liệu

```
DACS_DS_CART/
  data/
    stanford/   Yescarta-Cohort-Data.csv, Yescarta-Validation-Cohort-Data.csv, Yescarta-qPCR-Results.csv
    cibmtr/     in2001b_all.sas7bdat            (CIBMTR P-6094, chỉ mình bạn giữ)
  results/task2/ cart_cleaned.csv, cart_patients.csv   (VinCART đã làm sạch ở NV2, bí mật)
```
Tên file khác thì sửa đường dẫn trong `pc_run/config.json`. Bước nào thiếu file sẽ được bỏ qua, các bước khác vẫn chạy.

## 3. Chạy

```
python pc_run/run_pc.py                    # chạy mọi bước có đủ dữ liệu
python pc_run/run_pc.py --steps cibmtr     # chỉ một bước
```
Tám bước: `stanford_clean`, `stanford_crs`, `cibmtr`, `cibmtr_vin`, `audit`, `extras`, `forecast`, `iterations`, `check`.

| Bước | Làm gì |
|---|---|
| `stanford_clean`, `stanford_crs` | Làm sạch và chạy lại phần Stanford từ file gốc |
| `cibmtr` | NV4 + NV5 trên CIBMTR: 3 nhãn, 3 bộ biến, 6 mô hình, kiểm định theo thời gian, SHAP |
| `cibmtr_vin` | Áp mô hình CIBMTR lên 8 BN ALL của Vin, bảng đối chiếu y văn |
| `audit` | Vòng kiểm toán O/E: trung tâm có khác chuẩn quốc tế không, và cần bao nhiêu BN |
| `extras` | Mô hình thứ bậc 3 mức, đường quyết định lâm sàng, biến nào đáng thu thập thêm |
| `forecast`, `iterations` | Dự báo Latent ODE-LSTM và bảng so sánh số vòng |
| `check` | Tái lập số cũ (MAE 0,3224) |
Kết quả ghi vào `results/`; file có chữ `PRIVATE` hoặc thư mục `cibmtr_private/` chứa dự đoán từng bệnh nhân, không gửi ra ngoài.
Nhật ký thời gian từng bước: `results/pc_run_log.json`.

## 4. Số vòng: tôi đã chạy bao nhiêu, bạn nên chạy bao nhiêu

| Phần | Tôi đã chạy | Nên chạy trên PC | Thời gian (máy 2 lõi) |
|---|---|---|---|
| CIBMTR NV4/NV5 | 5-fold × 10 lần lặp, hoán vị 200, bootstrap 1.000, nền SHAP 12 BN | 20 lần lặp, hoán vị 2.000, bootstrap 2.000, nền SHAP 50 BN | 3 phút → khoảng 15-20 phút |
| Stanford CRS/ICANS | hoán vị 200, bootstrap 1.000 | giữ nguyên | 55 giây |
| Latent ODE-LSTM | 400 vòng Adam, 3 seed, LOPO 16 BN | **400 vòng, 10 seed** | 4 phút → khoảng 13 phút |

**Đừng tăng số vòng của Latent ODE-LSTM.** Tôi đã đo 400 / 1.000 / 2.000 vòng × 3 seed:

| Bài toán | 400 vòng | 1.000 vòng | 2.000 vòng |
|---|---|---|---|
| VinCART D60/D90 (MAE) | 0,3224 | 0,2854 | 0,3056 |
| Stanford D21/D28 (MAE) | 0,6200 | 0,6801 | 0,7266 |

Trên VinCART, 1.000 vòng nhìn tốt hơn nhưng bootstrap ghép cặp theo bệnh nhân cho khoảng tin cậy bao gồm 0, còn 2.000 vòng tệ hơn 1.000 vòng có ý nghĩa. Trên Stanford thì càng thêm vòng càng tệ, cả ba so sánh đều có ý nghĩa thống kê. Đó là quá khớp, không phải huấn luyện chưa đủ. Muốn kết quả chắc hơn thì tăng **số seed**, không tăng số vòng.

Phần CIBMTR thì ngược lại: tăng số lần lặp kiểm định chéo, hoán vị và bootstrap chỉ làm hẹp khoảng tin cậy, không gây quá khớp, nên chạy nhiều hơn là có lợi.

Sửa số vòng trong `pc_run/config.json`:
- `cibmtr.cv_repeats`: số lần lặp kiểm định chéo 5-fold (mỗi lần lặp = 5 lần huấn luyện cho mỗi mô hình).
- `cibmtr.n_perm`, `cibmtr.n_boot`: số lần hoán vị và bootstrap (chỉ tính lại AUC, rất nhanh).
- `forecast.niters`: số vòng tối ưu Adam khi huấn luyện Latent ODE-LSTM trên Stanford; `forecast.ft_iters`: số vòng tinh chỉnh trên VinCART; `forecast.seeds`: các seed.
- `iteration_study.iters`, `iteration_study.seeds`: bảng so sánh số vòng.

## 5. Quy tắc dữ liệu (bắt buộc)

- CIBMTR P-6094: không chia sẻ, không sao chép cho người khác, không ghép dòng với dữ liệu bệnh nhân khác, ghi nguồn CIBMTR khi trình bày, xoá khi xong việc.
- VinCART: không rời máy của bạn. Code chỉ áp mô hình học từ CIBMTR lên Vin, không gộp dòng.
- Stanford: công khai (ODC PDDL), chia sẻ được.
