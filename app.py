import streamlit as st
import pandas as pd
import numpy as np
import os
import joblib
from sklearn.ensemble import IsolationForest

# --- CẤU HÌNH GIAO DIỆN ---
st.set_page_config(page_title="AutoTraj AI - Kiểm Định GPS", layout="wide")

# --- HÀM TRÍCH XUẤT ĐẶC TRƯNG & DỰ ĐOÁN AI THẬT ---
def extract_features(df):
    features = []
    cols_lower = {str(c).lower(): c for c in df.columns}
    lat_col = cols_lower.get('lat') or cols_lower.get('latitude') or df.columns[0]
    lon_col = cols_lower.get('lon') or cols_lower.get('long') or cols_lower.get('longitude') or df.columns[1]
    
    for i in range(1, len(df) - 1):
        try:
            lat_prev, lon_prev = float(df.loc[i-1, lat_col]), float(df.loc[i-1, lon_col])
            lat_curr, lon_curr = float(df.loc[i, lat_col]), float(df.loc[i, lon_col])
            lat_next, lon_next = float(df.loc[i+1, lat_col]), float(df.loc[i+1, lon_col])
            
            dist_prev = ((lat_curr - lat_prev)**2 + (lon_curr - lon_prev)**2)**0.5 * 111000
            dist_next = ((lat_next - lat_curr)**2 + (lon_next - lon_curr)**2)**0.5 * 111000
            dist_direct = ((lat_next - lat_prev)**2 + (lon_next - lon_prev)**2)**0.5 * 111000
            detour_factor = (dist_prev + dist_next) - dist_direct 
            
            features.append([dist_prev, dist_next, detour_factor])
        except Exception:
            features.append([0, 0, 0])
    return np.array(features), lat_col, lon_col

@st.cache_resource
def load_or_train_model():
    model_path = "models/isolation_forest_gps.pkl"
    if os.path.exists(model_path):
        return joblib.load(model_path)
    else:
        model = IsolationForest(contamination=0.05, random_state=42)
        dummy_X = np.array([[5.0, 5.0, 0.1]] * 100)
        model.fit(dummy_X)
        return model

ai_model = load_or_train_model()

# --- KHỞI TẠO SESSION STATE ---
if "current_file_name" not in st.session_state:
    st.session_state["current_file_name"] = None
if "analyzed" not in st.session_state:
    st.session_state["analyzed"] = False

# --- SIDEBAR: THANH ĐIỀU KHIỂN & TẢI FILE ---
with st.sidebar:
    st.markdown("### 📂 Tải Dữ Liệu Hành Trình")
    uploaded_file = st.file_uploader("Tải lên file định dạng CSV", type=["csv"])
    
    # XỬ LÝ KHI ĐỔI FILE (XÓA KẾT QUẢ CŨ NGAY LẬP TỨC)
    if uploaded_file is not None:
        if st.session_state["current_file_name"] != uploaded_file.name:
            st.session_state["current_file_name"] = uploaded_file.name
            st.session_state["analyzed"] = False
            for key in ["res_df", "total_points", "valid_points", "suspect_count", "lat_col", "lon_col"]:
                if key in st.session_state:
                    del st.session_state[key]
            st.rerun()

        df = pd.read_csv(uploaded_file)
        st.success(f"Đã tải thành công: {uploaded_file.name}")
        
        st.markdown("---")
        if st.button("🚀 Bắt Đầu Phân Tích AI", type="primary", use_container_width=True):
            df['AI_Label'] = 1 
            
            if len(df) > 2:
                features, lat_col, lon_col = extract_features(df)
                if len(features) > 0:
                    preds = ai_model.predict(features)
                    df.loc[1:len(df)-2, 'AI_Label'] = preds

            df['Trạng thái AI'] = df['AI_Label'].apply(lambda x: 'Bình thường' if x == 1 else 'Bất thường')
            df['Trạng thái kiểm định'] = df['AI_Label'].apply(lambda x: 'An toàn' if x == 1 else '⚠️ Cần kiểm tra')

            total = len(df)
            suspect = int((df['AI_Label'] == -1).sum())

            # Lưu toàn bộ trạng thái vào session state để giữ giao diện khi tải CSV
            st.session_state["analyzed"] = True
            st.session_state["res_df"] = df
            st.session_state["total_points"] = total
            st.session_state["suspect_count"] = suspect
            
            cols_l = {str(c).lower(): c for c in df.columns}
            st.session_state["lat_col"] = cols_l.get('lat') or cols_l.get('latitude') or df.columns[0]
            st.session_state["lon_col"] = cols_l.get('lon') or cols_l.get('long') or cols_l.get('longitude') or df.columns[1]
            st.rerun()
    else:
        # Nếu người dùng xóa file trên giao diện
        if st.session_state["current_file_name"] is not None:
            st.session_state["current_file_name"] = None
            st.session_state["analyzed"] = False
            for key in ["res_df", "total_points", "suspect_count", "lat_col", "lon_col"]:
                if key in st.session_state:
                    del st.session_state[key]
            st.rerun()

# --- MAIN CONTENT ---
st.title("🛡️ AutoTraj AI - Hệ Thống Kiểm Định Và Phát Hiện Bất Thường GPS")
st.markdown("---")

if uploaded_file is None:
    st.info("👈 Vui lòng tải file hành trình CSV lên Sidebar để bắt đầu.")
elif not st.session_state.get("analyzed", False):
    st.warning("⚠️ Đã tải file lên thành công. Vui lòng bấm nút **'Bắt Đầu Phân Tích AI'** ở Sidebar để chạy mô hình.")
else:
    total = st.session_state.get("total_points", 0)
    suspect = st.session_state.get("suspect_count", 0)
    res_df = st.session_state.get("res_df")
    l_col = st.session_state.get("lat_col")
    lo_col = st.session_state.get("lon_col")

    st.markdown("### 📊 Kết Quả Tổng Quan AI")
    col1, col2, col3 = st.columns(3)
    col1.metric("Tổng số điểm hành trình", total)
    col2.metric("Số điểm phân tích", total)
    col3.metric("Số điểm nghi vấn lỗi (AI bắt)", suspect, delta_color="inverse")

    # TÁCH RÕ 3 TRẠNG THÁI THEO YÊU CẦU NGHIỆM THU
    if total < 3:
        st.warning("🟡 Trạng thái: **Không đủ dữ liệu** để trích xuất đặc trưng không gian (cần ít nhất 3 điểm tọa độ).")
    elif suspect == 0:
        st.success("🟢 Trạng thái: **Không bị AI cảnh báo (An toàn)** - Hành trình chuẩn xác, không phát hiện điểm bất thường.")
    else:
        st.error(f"🔴 Trạng thái: **Cần kiểm tra** - AI phát hiện {suspect} điểm lệch quỹ đạo bất thường trong hành trình!")

    st.markdown("### 🗺️ Biểu Đồ Quỹ Đạo & Điểm Bất Thường")
    if l_col in res_df.columns and lo_col in res_df.columns:
        chart_data = res_df[[lo_col, l_col, 'AI_Label']].copy()
        chart_data.columns = ['longitude', 'latitude', 'status']
        st.scatter_chart(chart_data, x='longitude', y='latitude', color='status', size=30)

    st.markdown("### 📋 Bảng Chi Tiết Dữ Liệu & Gắn Nhãn AI")
    st.dataframe(res_df, use_container_width=True)

    st.markdown("### 📥 Xuất Dữ Liệu Báo Cáo")
    csv_bytes = res_df.to_csv(index=False, encoding='utf-8-sig').encode('utf-8-sig')
    st.download_button(
        label="📥 Tải file CSV kết quả phân tích",
        data=csv_bytes,
        file_name=f"autotraj_ai_result_{st.session_state.get('current_file_name', 'data')}",
        mime="text/csv"
    )