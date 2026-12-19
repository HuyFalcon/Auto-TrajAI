import os
import glob
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
import joblib

def extract_features(df):
    """Trích xuất các đặc trưng theo yêu cầu của thầy"""
    features = []
    
    # Giả định các cột lat, lon, time
    cols_lower = {str(c).lower(): c for c in df.columns}
    lat_col = cols_lower.get('lat') or cols_lower.get('latitude') or df.columns[0]
    lon_col = cols_lower.get('lon') or cols_lower.get('long') or cols_lower.get('longitude') or df.columns[1]
    
    for i in range(1, len(df) - 1):
        try:
            # Tọa độ các điểm trước, hiện tại, sau
            lat_prev, lon_prev = float(df.loc[i-1, lat_col]), float(df.loc[i-1, lon_col])
            lat_curr, lon_curr = float(df.loc[i, lat_col]), float(df.loc[i, lon_col])
            lat_next, lon_next = float(df.loc[i+1, lat_col]), float(df.loc[i+1, lon_col])
            
            # 1. Khoảng cách và tốc độ trước điểm đang xét
            dist_prev = ((lat_curr - lat_prev)**2 + (lon_curr - lon_prev)**2)**0.5 * 111000
            
            # 2. Khoảng cách đến điểm kế tiếp
            dist_next = ((lat_next - lat_curr)**2 + (lon_next - lon_curr)**2)**0.5 * 111000
            
            # 3. Mức độ vòng ra rồi quay lại (độ chụm góc / hướng đột ngột)
            # Tính khoảng cách trực tiếp từ prev đến next so với đi qua curr
            dist_direct = ((lat_next - lat_prev)**2 + (lon_next - lon_prev)**2)**0.5 * 111000
            detour_factor = (dist_prev + dist_next) - dist_direct 
            
            features.append([dist_prev, dist_next, detour_factor])
        except Exception:
            features.append([0, 0, 0])
            
    return np.array(features)

def train_isolation_forest():
    print("--- Bắt đầu huấn luyện mô hình Isolation Forest ---")
    
    # Tìm các file hành trình gốc để huấn luyện (ví dụ dùng các file csv trong thư mục processed)
    train_files = glob.glob("processed/trip_*/*.csv")
    if not train_files:
        # Nếu chưa có thư mục trip_*, ta quét tạm các file csv bất kỳ
        train_files = glob.glob("*.csv")
        
    all_features = []
    for f in train_files[:3]:  # Dùng 3 hành trình gốc để huấn luyện[cite: 7]
        if "top5" in f or "test_case" in f:
            continue
        df = pd.read_csv(f)
        feat = extract_features(df)
        if len(feat) > 0:
            all_features.append(feat)
            
    if not all_features:
        print("Lỗi: Không tìm thấy dữ liệu hành trình gốc để huấn luyện!")
        return
        
    X_train = np.vstack(all_features)
    
    # Khởi tạo và huấn luyện mô hình Isolation Forest[cite: 7]
    # contamination ước lượng tỉ lệ điểm bất thường trong dữ liệu (ví dụ 5%)
    model = IsolationForest(contamination=0.05, random_state=42)
    model.fit(X_train)
    
    # Lưu mô hình đã huấn luyện để sử dụng lại[cite: 7]
    os.makedirs("models", exist_ok=True)
    model_path = "models/isolation_forest_gps.pkl"
    joblib.dump(model, model_path)
    
    print(f"Huấn luyện thành công! Đã lưu mô hình tại: {model_path}")

if __name__ == "__main__":
    train_isolation_forest()