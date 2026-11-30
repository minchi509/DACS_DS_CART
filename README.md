# Data-driven Analysis and AI Prediction for CAR-T Cell Therapy

Mã nguồn của đồ án cơ sở ngành Khoa học dữ liệu (Trường Đại học Bách Khoa, ĐHQG-HCM), phân tích dữ liệu
thử nghiệm lâm sàng pha I **VinCART**: 16 bệnh nhân bạch cầu cấp dòng lympho B (ALL) và u lympho không Hodgkin
dòng B (NHL) được điều trị bằng tế bào CAR-T nhắm CD19 sản xuất tại chỗ ở Vinmec [1].

```
File Excel gốc → làm sạch, kiểm chứng → phân tích khám phá → dự đoán CRS + SHAP → Latent ODE-LSTM dự báo CAR-T
```

Nội dung chính:

- **Làm sạch có kiểm chứng:** đọc Excel theo từng ô, ghi nhật ký mọi sửa đổi kèm địa chỉ ô gốc; dữ liệu sạch
  phải tính lại khớp 22 chỉ tiêu đã công bố trong [1] thì chương trình mới chạy tiếp.
- **Dự đoán CRS** bằng Logistic Regression, Decision Tree, Random Forest, XGBoost chỉ với 8 biến có trước khi
  truyền; đánh giá bằng leave-one-out, AUC leave-pair-out và kiểm định hoán vị; giá trị Shapley tính chính xác.
- **Latent ODE-LSTM** [2] cài lại trên NumPy (tự viết bộ lấy đạo hàm ngược, kiểm tra bằng sai phân hữu hạn),
  tái hiện thí nghiệm spiral, rồi dự báo số lượng CAR-T ngày 60/90 từ dữ liệu đến ngày 30; so sánh với LOCF,
  GRU, Latent ODE-RNN và mô hình động học của Stein và cộng sự [3]; thử thông tin nền, IL-6, tế bào B và
  bệnh nhân ảo.

> **Dữ liệu không có trong repo.** Đây là dữ liệu thử nghiệm lâm sàng (NCT06027957), chỉ được cung cấp theo
> yêu cầu. Xem [Dữ liệu](#dữ-liệu).

## Mục lục

1. [Kết quả chính](#kết-quả-chính)
2. [Cấu trúc repo](#cấu-trúc-repo)
3. [Cài đặt](#cài-đặt)
4. [Dữ liệu](#dữ-liệu)
5. [Chạy lại kết quả](#chạy-lại-kết-quả)
6. [Kiểm tra tính tái lập](#kiểm-tra-tính-tái-lập)
7. [Chạy mã PyTorch gốc của tác giả Latent ODE-LSTM](#chạy-mã-pytorch-gốc-của-tác-giả-latent-ode-lstm)
8. [Tài liệu tham khảo](#tài-liệu-tham-khảo)

## Kết quả chính

**Dự đoán CRS** (13 có, 3 không; 8 biến trước truyền). Không mô hình nào tốt hơn mô hình luôn đoán "có CRS".

| Mô hình | Accuracy | F1 | AUC leave-pair-out | p hoán vị |
|---|---|---|---|---|
| Luôn đoán "có CRS" | 0,812 | 0,897 | 0,500 | - |
| Logistic Regression | 0,688 | 0,815 | 0,051 | 0,98 |
| Decision Tree | 0,562 | 0,719 | 0,368 | 0,77 |
| Random Forest | 0,812 | 0,897 | 0,128 | 0,90 |
| Gradient Boosting (thay XGBoost) | 0,750 | 0,857 | 0,231 | 0,88 |

**Dự báo log10 CAR-T ngày 60/90** (leave-one-patient-out, 16 bệnh nhân, 3 seed). MAE 0,32 nghĩa là sai trung bình khoảng 2 lần.

| Mô hình | MAE (± SD qua seed) |
|---|---|
| LOCF (giữ giá trị ngày 30) | 0,807 |
| Tỉ lệ trung bình | 0,407 |
| Mô hình động học Stein (6 tham số) | 0,325 |
| GRU | 0,499 ± 0,071 |
| Latent ODE-RNN | 0,362 ± 0,047 |
| Latent ODE-RNN + gradient clipping | 0,302 ± 0,012 |
| Latent ODE-LSTM | 0,322 ± 0,002 |
| Latent ODE-LSTM + 300 bệnh nhân ảo | 0,317 ± 0,029 |

- Mọi mô hình Latent ODE tốt hơn LOCF có ý nghĩa (Wilcoxon p ≤ 0,005), nhưng chưa khác "tỉ lệ trung bình"
  có ý nghĩa với 16 bệnh nhân.
- Gradient clipping loại bỏ các lần bùng nổ gradient của ODE-RNN (2/48 lần chạy, chuẩn gradient tới 2,4 × 10⁷);
  ODE-LSTM không bùng nổ (chuẩn lớn nhất 336) và gần như không đổi khi mất 2/5 điểm đầu vào.
- Thêm IL-6 vào thông tin nền hoặc tế bào B làm kênh thứ hai làm kết quả kém đi (MAE 0,39).

| | |
|---|---|
| ![MAE dự báo CAR-T](figures/cart_forecast_mae.png) | ![Chuẩn gradient](figures/cart_forecast_gradnorm.png) |
| MAE theo mô hình, chấm đen là từng seed | Chuẩn gradient lớn nhất mỗi lần huấn luyện |
| ![Spiral](figures/spiral_irregular30.png) | ![So sánh mô hình CRS](figures/crs_model_comparison.png) |
| Spiral 30 điểm không đều: tái tạo và ngoại suy | So sánh 4 mô hình dự đoán CRS |

## Cấu trúc repo

```
DACS_DS_CART/
├── README.md               hướng dẫn này
├── requirements.txt        thư viện cần cài
├── run_all.py              chạy lại toàn bộ theo thứ tự
├── data/README.md          cách đặt file dữ liệu (dữ liệu KHÔNG có trong repo)
├── src/
│   ├── vincart/            làm sạch, kiểm chứng, từ điển dữ liệu, thống kê, EDA, mô hình CRS, Shapley
│   └── odelstm/            autodiff NumPy, Latent ODE-RNN/LSTM, GRU, spiral, mô hình động học, dự báo CAR-T
├── scripts/                một script cho mỗi bước (xem bảng ở mục Chạy lại kết quả)
│   └── pc_pytorch/         bản vá tối thiểu để chạy mã PyTorch gốc của tác giả
├── notebooks/              01 làm sạch dữ liệu, 02 phân tích khám phá
├── tests/                  kiểm tra đạo hàm bằng sai phân hữu hạn
├── docs/                   rà soát mã nguồn công khai của Latent ODE-LSTM so với bài báo
└── figures/                hình tổng hợp dùng trong README
```

Khi chạy, mọi bảng, hình và log được ghi vào thư mục `results/` (thư mục này không đưa lên GitHub vì chứa số
liệu từng bệnh nhân).

## Cài đặt

Cần **Python 3.10 trở lên**. Không cần GPU, không cần PyTorch.

**Windows (cho người mới):**

1. Cài Python từ <https://www.python.org/downloads/>. Khi cài, **đánh dấu ô "Add python.exe to PATH"**.
2. Tải mã nguồn: bấm nút **Code → Download ZIP** trên trang GitHub rồi giải nén, ví dụ vào `D:\DACS_DS_CART`.
   Nếu đã cài Git: `git clone https://github.com/minchi509/DACS_DS_CART.git`.
3. Mở thư mục đó trong File Explorer, bấm vào thanh địa chỉ, gõ `cmd` rồi Enter để mở cửa sổ dòng lệnh đúng thư mục.
4. Gõ lần lượt từng dòng, mỗi dòng Enter một lần:

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

**macOS / Linux:**

```bash
git clone https://github.com/minchi509/DACS_DS_CART.git
cd DACS_DS_CART
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Tùy chọn, để đối chiếu với thư viện chuẩn: `pip install xgboost shap jupyter pytest`. Khi có `xgboost`, mô hình
thứ tư dùng XGBoost thật; khi không có, chương trình dùng `GradientBoostingClassifier` với cùng siêu tham số.

Kiểm tra cài đặt (phải in 5 dòng `OK`):

```bash
python tests/test_autograd.py
```

## Dữ liệu

Chép file Excel gốc của nhóm nghiên cứu VinCART (4 sheet, khóa số liệu 14/05/2025) vào thư mục `data/` và đặt
tên là **`cart_raw.xlsx`**. Xem `data/README.md`. File dữ liệu và thư mục `results/` đã được chặn trong
`.gitignore`; nếu tải lên GitHub bằng cách kéo thả trên trình duyệt thì `.gitignore` không có tác dụng, nên
không kéo thả các thư mục này.

## Chạy lại kết quả

Chạy toàn bộ với cấu hình như báo cáo (khoảng 3-5 giờ trên máy 4 nhân):

```bash
python run_all.py
```

Chạy cấu hình kiểm chứng với 500 lần hoán vị và 10 seed (khoảng 8-12 giờ, nên chạy qua đêm):

```bash
python run_all.py --full
```

Chạy riêng một số bước, ví dụ làm sạch và phân tích khám phá: `python run_all.py --only 2 3`.

| Bước | Nội dung | Script | Thời gian ước tính |
|---|---|---|---|
| 0 | Kiểm tra đạo hàm của bộ autodiff | `tests/test_autograd.py` | < 1 phút |
| 1 | Từ điển dữ liệu (77 biến) | `scripts/task1_data_dictionary.py` | < 1 phút |
| 2 | Làm sạch + kiểm chứng 22 chỉ tiêu | `scripts/task2_clean.py` | < 1 phút |
| 3 | Phân tích khám phá (10 biểu đồ, kiểm định) | `scripts/task3_eda.py` | 1-2 phút |
| 4 | Dự đoán CRS + SHAP | `scripts/task4_5_crs_shap.py` | 10-30 phút |
| 10 | SHAP cho nhãn CRS mức ≥ 2 | `scripts/task5_shap_crs_ge2.py` | < 1 phút |
| 5 | Spiral: Latent ODE-RNN và Latent ODE-LSTM ± gradient clipping | `scripts/group2_spiral_numpy.py` | 60-80 phút |
| 6 | Dự báo CAR-T ngày 60/90, đủ dữ liệu | `scripts/group2_cart_forecast.py` | 40-50 phút |
| 7, 8 | Dự báo khi thiếu dữ liệu (huấn luyện có và không che điểm) | `scripts/group2_cart_forecast.py --missing` | 2 × 15-20 phút |
| 12 | Mở rộng: IL-6, tế bào B, bệnh nhân ảo | `scripts/group2_cart_forecast.py --extension` | 30-45 phút |
| 9 | So sánh cặp, khoảng tin cậy bootstrap, vẽ hình | `scripts/group2_analyze.py` | < 1 phút |
| 11 | Tạo lại 2 notebook | `scripts/make_notebooks.py` | < 1 phút |
| 13 | Chép hình tổng hợp sang `figures/` | `scripts/collect_figures.py` | < 1 phút |

Phần dự báo CAR-T đọc **file đã làm sạch** `results/task2/cart_cleaned.csv` và `results/task2/cart_patients.csv`
(đầu ra của bước 2), không đọc lại Excel. Có thể thay bằng một bản làm sạch khác cùng định dạng:

```bash
python scripts/group2_cart_forecast.py --input duong_dan/cart_cleaned.csv --tag kiem_tra
python scripts/group2_analyze.py
```

Mở notebook: `jupyter notebook`, chọn thư mục `notebooks`.

**Số vòng khuyến nghị:**

| Phần | Cấu hình mặc định | Khuyến nghị để kiểm chứng | Lý do |
|---|---|---|---|
| Kiểm định hoán vị (dự đoán CRS) | 50 lần, 3 seed | 500 lần, 10 seed | p nhỏ nhất đo được là 1/(số lần + 1) |
| Spiral | 200 chuỗi, 750 vòng, 2 seed | 3 seed; 1000 chuỗi nếu RAM ≥ 16 GB | 1000 chuỗi cần khoảng 7 GB RAM cho mỗi tiến trình |
| Dự báo CAR-T | 400 vòng, 3 seed | 400 vòng, 10 seed | đo độ ổn định huấn luyện qua nhiều lần chạy |
| Bản mở rộng | 3 seed, 300 bệnh nhân ảo | 10 seed | bệnh nhân ảo làm kết quả dao động giữa các seed hơn |

## Kiểm tra tính tái lập

- Làm sạch, phân tích khám phá và các mô hình đơn giản không có ngẫu nhiên nên phải trùng khớp tuyệt đối.
- Logistic Regression, Decision Tree trùng khớp; Random Forest, boosting trùng khớp khi cùng phiên bản
  scikit-learn (đã chạy với 1.9.1).
- Mạng nơ-ron NumPy: cùng seed và cùng phiên bản NumPy cho cùng kết quả; khác phiên bản hoặc CPU có thể lệch ở
  chữ số thập phân thứ 3. Nên so trung bình và độ lệch chuẩn qua các seed.

## Chạy mã PyTorch gốc của tác giả Latent ODE-LSTM

```bash
pip install torch torchdiffeq
git clone https://github.com/CeciliaCoelho/LatentODELSTM
python scripts/pc_pytorch/patch_author_spiral.py LatentODELSTM
```

Script tạo bản sao mã gốc chỉ thêm seed, cờ `--clip` và file log, rồi in ra các lệnh chạy. Kết quả PyTorch
không trùng số với bản NumPy (khác bộ sinh số ngẫu nhiên, khác số chuỗi), chỉ nên so xu hướng. Các điểm khác
nhau giữa mã công khai và bài báo được ghi trong `docs/author_code_review.md`.

## Tài liệu tham khảo

1. L. T. Nguyen et al., "Outcomes of point-of-care manufactured CAR T cell therapy for B cell acute lymphoblastic
   leukemia and non-Hodgkin lymphoma in Vietnam," *Molecular Therapy: Oncology*, 34, 201156, 2026.
   doi:10.1016/j.omton.2026.201156
2. C. Coelho, M. F. P. Costa, L. L. Ferrás, "Enhancing continuous time series modelling with a latent ODE-LSTM
   approach," *Applied Mathematics and Computation*, 475, 128727, 2024. doi:10.1016/j.amc.2024.128727
3. A. M. Stein et al., "Tisagenlecleucel model-based cellular kinetic analysis of chimeric antigen receptor-T
   cells," *CPT: Pharmacometrics & Systems Pharmacology*, 8(5), 285-295, 2019. doi:10.1002/psp4.12388
4. Y. Rubanova, R. T. Q. Chen, D. Duvenaud, "Latent ordinary differential equations for irregularly-sampled time
   series," *NeurIPS*, 2019.
5. A. Airola et al., "An experimental comparison of cross-validation techniques for estimating the area under the
   ROC curve," *Computational Statistics & Data Analysis*, 55(4), 1828-1844, 2011.

## Tác giả

Nguyễn Minh Trí, Khoa Khoa học Ứng dụng, Trường Đại học Bách Khoa, ĐHQG-HCM.
Giảng viên hướng dẫn: GS. Phan Thành An; đồng hướng dẫn: TS. Hoàng Thanh Vân.
