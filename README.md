# AutoTraj AI - Hệ Thống Kiểm Định Và Phát Hiện Bất Thường GPS

## Cấu trúc

```text
Auto-TrajAI/
├── app.py                        # Giao diện web Streamlit kiểm định & trực quan hóa
├── train_AI.py                   # Script huấn luyện mô hình Isolation Forest
├── requirements.txt              # Danh sách thư viện Python
├── data/
│   └── Location.csv              # Dữ liệu quỹ đạo GPS thực tế 30km tại địa bàn hà nội 
├── models/
│   └── isolation_forest_gps.pkl  # Mô hình Isolation Forest đã huấn luyện
├── test_case/
│   ├── test_case_1_offset_30m.csv ... test_case_3_offset_30m.csv   # Bộ test lệch 30m
│   ├── test_case_4_offset_50m.csv ... test_case_6_offset_50m.csv   # Bộ test lệch 50m
│   └── test_case_7_offset_100m.csv ... test_case_9_offset_100m.csv # Bộ test lệch 100m
└── README.md                     # Tài liệu tổng quan & hướng dẫn
## Hướng dẫn cai dat va khoi chay

1. Cài đặt thư viện:
pip install -r requirements.txt

2. Khởi chạy giao diện web:
python -m streamlit run app.py
