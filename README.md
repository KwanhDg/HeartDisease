# Hệ thống dự đoán bệnh tim (End‑to‑End + Streamlit)

Dự án xây dựng pipeline máy học dự đoán bệnh tim từ dữ liệu Cleveland và triển khai demo tương tác bằng Streamlit.

- Thuật toán: KNN (tối ưu k), Decision Tree (tối ưu độ sâu), Gaussian Naive Bayes, KMeans (unsupervised, ánh xạ cụm→nhãn), Stacking Ensemble.
- Kỹ thuật: preprocessing bằng Pipeline/ColumnTransformer, impute, scale, one‑hot, feature engineering (các đặc trưng dẫn xuất) và chọn đặc trưng bằng Mutual Information.
- Demo: ứng dụng Streamlit nhập đặc trưng bệnh nhân và dự đoán đa mô hình, hiển thị xác suất, biểu quyết đa số và khuyến nghị.

---

## 1) Cấu trúc thư mục

```
HocMayNangCao/
├─ heart_disease_app.py         # Ứng dụng Streamlit
├─ Demo.ipynb                   # Thử nghiệm mô hình và đánh giá
├─ Heart.ipynb                  # EDA, preprocessing, feature engineering, tạo splits
├─ requirements.txt             # Môi trường Python
├─ run_app.bat                  # Script cài đặt & chạy app (Windows)
├─ Heart_disease_cleveland_new.csv  # Dữ liệu gốc
├─ pairwise_distribution.pdf    # Biểu đồ pairplot được lưu
└─ splits/                      # Dữ liệu đã xử lý & chia tập
   ├─ raw_train.csv
   ├─ raw_val.csv
   ├─ raw_test.csv
   ├─ fe_train.csv
   ├─ fe_val.csv
   └─ fe_test.csv
```

---

## 2) Cài đặt nhanh (Windows)

Yêu cầu: Python 3.10+ (khuyến nghị), pip đã sẵn sàng.

- Cách 1: Dùng script có sẵn

```bat
# Tại thư mục HocMayNangCao
run_app.bat
```

- Cách 2: Thủ công với virtualenv

```bat
# Tại thư mục HocMayNangCao
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
streamlit run heart_disease_app.py
```

Ứng dụng sẽ mở trên trình duyệt (mặc định http://localhost:8501).

---

## 3) Chạy demo Streamlit

- Chọn hồ sơ ví dụ hoặc nhập thủ công các đặc trưng.
- App tự ánh xạ đầu vào về schema FE và chạy 4 mô hình (KNN/DT/NB/Ensemble).
- Kết quả hiển thị:
  - Nhãn dự đoán từng mô hình + xác suất (nếu có).
  - Biểu quyết đa số và mức tự tin của Ensemble.
  - Khuyến nghị tổng quát dựa trên kết quả.

---

## 4) Thuật toán & quy trình huấn luyện

- KNN: chọn k bằng StratifiedKFold cross‑validation, huấn luyện trên đặc trưng FE.
- Decision Tree: chọn `max_depth` bằng CV, đánh giá trên val/test.
- Gaussian Naive Bayes: so sánh giữa bộ đặc trưng RAW vs FE.
- KMeans: phân cụm (k=2) và gán nhãn theo đa số trên tập train (mục đích tham khảo).
- Stacking Ensemble: kết hợp KNN + DT + NB, meta‑learner là KNN (stack_method=predict_proba).

Tiền xử lý & FE (trong `Heart.ipynb`):
- Pipeline/ColumnTransformer: SimpleImputer, StandardScaler, OneHotEncoder.
- Feature engineering: bổ sung một số đặc trưng dẫn xuất (ví dụ tỉ lệ nhịp tim), rời rạc hóa tuổi.
- Chọn đặc trưng theo Mutual Information (top 13) và lưu các split RAW/FE vào `splits/`.

---

## 5) Kết quả tiêu biểu (từ notebook Demo)

- KNN (FE): test accuracy tới khoảng ~0.90 (tùy lần chạy/tối ưu).
- Gaussian Naive Bayes: tăng từ ~0.39 (RAW) lên ~0.87 (FE).
- Decision Tree (FE): ~0.77.
- Stacking Ensemble (FE): ~0.74–0.81.

Lưu ý: Kết quả phụ thuộc seed, dữ liệu chia tập và môi trường thư viện.

---

## 6) Tái tạo dữ liệu & thí nghiệm

- Mở `Heart.ipynb` và chạy tuần tự để:
  - Tiền xử lý dữ liệu gốc, tạo feature engineering và chọn đặc trưng.
  - Xuất các file `raw_*.csv` và `fe_*.csv` vào thư mục `splits/`.
- Mở `Demo.ipynb` để:
  - Huấn luyện/đánh giá các thuật toán (KNN/DT/NB/KMeans/Ensemble) trên RAW vs FE.
  - So sánh và trực quan hóa kết quả.

---

## 7) Ghi chú

- Dự án cố định seed để tăng tính tái lập (numpy/sklearn/…); tuy nhiên vẫn có sai khác nhỏ giữa môi trường.
- Ứng dụng Streamlit sẽ huấn luyện nhanh các mô hình trên dữ liệu FE (`fe_train.csv` + `fe_val.csv`) khi khởi động để phục vụ demo tương tác.

---

## 8) Bản quyền & giấy phép

Hiện chưa đính kèm giấy phép. Vui lòng liên hệ nếu muốn sử dụng ngoài mục đích học tập.

---

## 9) Liên hệ

Nếu có góp ý/vấn đề, vui lòng mở issue trên GitHub hoặc liên hệ tác giả dự án.
