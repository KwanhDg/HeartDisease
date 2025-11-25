import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import StackingClassifier
from sklearn.metrics import accuracy_score

# Page config
st.set_page_config(
    page_title="Dự đoán Bệnh Tim",
    page_icon="🫀",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        text-align: center;
        margin-bottom: 2rem;
        color: #1f77b4;
    }
    .prediction-box {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
        border-left: 5px solid #1f77b4;
    }
    .positive-result {
        background-color: #ffebee;
        border-left-color: #f44336;
        color: #c62828;
    }
    .negative-result {
        background-color: #e8f5e8;
        border-left-color: #4caf50;
        color: #2e7d32;
    }
    .metric-container {
        background-color: white;
        padding: 1rem;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Load models function
@st.cache_data
def load_models():
    """Tải/huấn luyện nhanh các mô hình cho demo"""
    try:
        # Load the data to get feature names
        X_train_fe = pd.read_csv("splits/fe_train.csv").drop("target", axis=1)
        X_val_fe = pd.read_csv("splits/fe_val.csv").drop("target", axis=1)
        X_final_fe = pd.concat([X_train_fe, X_val_fe], axis=0).reset_index(drop=True)
        
        # Train models (simplified version)
        y_train_fe = pd.read_csv("splits/fe_train.csv")["target"]
        y_val_fe = pd.read_csv("splits/fe_val.csv")["target"]
        y_final_fe = pd.concat([y_train_fe, y_val_fe], axis=0).reset_index(drop=True)
        
        # Train models
        knn_model = KNeighborsClassifier(n_neighbors=7)
        dt_model = DecisionTreeClassifier(max_depth=4, random_state=42)
        nb_model = GaussianNB()
        
        knn_model.fit(X_final_fe, y_final_fe)
        dt_model.fit(X_final_fe, y_final_fe)
        nb_model.fit(X_final_fe, y_final_fe)
        
        # Ensemble
        ensemble_model = StackingClassifier(
            estimators=[
                ("knn", knn_model),
                ("dt", dt_model),
                ("nb", nb_model),
            ],
            final_estimator=KNeighborsClassifier(n_neighbors=7),
            stack_method="predict_proba",
            passthrough=False
        )
        ensemble_model.fit(X_final_fe, y_final_fe)
        
        return {
            'knn': knn_model,
            'dt': dt_model,
            'nb': nb_model,
            'ensemble': ensemble_model,
            'features': list(X_final_fe.columns)
        }
    except Exception as e:
        st.error(f"Lỗi tải mô hình: {e}")
        return None

# Example patients
example_patients = {
    # Ví dụ theo dữ liệu gốc (các cột raw)
    "Ví dụ 1 (Không bệnh tim)": {
        'age': 58, 'sex': 1, 'cp': 2, 'trestbps': 131, 'chol': 250, 'fbs': 0,
        'restecg': 1, 'thalach': 150, 'exang': 0, 'oldpeak': 1.0, 'slope': 1,
        'ca': 0, 'thal': 3
    },
    "Ví dụ 2 (Nguy cơ bệnh tim)": {
        'age': 65, 'sex': 1, 'cp': 3, 'trestbps': 140, 'chol': 240, 'fbs': 0,
        'restecg': 0, 'thalach': 120, 'exang': 1, 'oldpeak': 2.0, 'slope': 0,
        'ca': 2, 'thal': 1
    },
    "Ví dụ 3 (Bệnh nhân nữ)": {
        'age': 45, 'sex': 0, 'cp': 1, 'trestbps': 120, 'chol': 230, 'fbs': 0,
        'restecg': 1, 'thalach': 140, 'exang': 0, 'oldpeak': 0.5, 'slope': 2,
        'ca': 0, 'thal': 3
    }
}

def to_fe_features(raw: dict, feature_order: list) -> pd.DataFrame:
    """Convert raw patient inputs into FE features as used in Demo.ipynb.
    Expected FE columns include: thal_1.0, cp_3, thal_3.0, ca_0.0, exang_1, exang_0,
    oldpeak, thalach, slope_0, slope_1, hr_ratio, age, sex_1.
    """
    # Derived features
    age = float(raw.get('age', 58))
    thalach = float(raw.get('thalach', 150))
    hr_ratio = thalach / max(1.0, (220.0 - age))

    # One-hot / indicator features
    thal = int(raw.get('thal', 3))
    slope = int(raw.get('slope', 1))  # dataset uses 0..2
    cp = int(raw.get('cp', 0))        # 0..3
    ca = int(raw.get('ca', 0))
    exang = int(raw.get('exang', 0))  # 0/1
    sex = int(raw.get('sex', 1))      # 0=female,1=male

    fe = {
        'thal_1.0': 1 if thal == 1 else 0,
        'thal_3.0': 1 if thal == 3 else 0,
        'cp_3': 1 if cp == 3 else 0,
        'ca_0.0': 1 if ca == 0 else 0,
        'exang_1': 1 if exang == 1 else 0,
        'exang_0': 1 if exang == 0 else 0,
        'slope_0': 1 if slope == 0 else 0,
        'slope_1': 1 if slope == 1 else 0,
        'oldpeak': float(raw.get('oldpeak', 0.0)),
        'thalach': thalach,
        'hr_ratio': hr_ratio,
        'age': age,
        'sex_1': 1 if sex == 1 else 0,
    }

    # Ensure all required columns exist; fill missing with 0
    row = [fe.get(col, 0) for col in feature_order]
    return pd.DataFrame([row], columns=feature_order)

def main():
    # Header
    st.markdown('<h1 class="main-header">🫀 Hệ thống Dự đoán Bệnh Tim</h1>', unsafe_allow_html=True)
    
    # Load models
    models = load_models()
    if models is None:
        st.error("Could not load models. Please check if the data files exist.")
        return
    
    # Sidebar for example selection
    with st.sidebar:
        st.header("📋 Bắt đầu nhanh")
        selected_example = st.selectbox(
            "Chọn hồ sơ ví dụ",
            list(example_patients.keys())
        )
        
        if st.button("Tải ví dụ", type="primary"):
            st.session_state.example_loaded = selected_example
    
    # Main form
    st.header("📝 Nhập đặc trưng bệnh nhân")
    
    # Create form
    with st.form("patient_form"):
        col1, col2 = st.columns(2)
        
        # Initialize session state
        if 'example_loaded' not in st.session_state:
            st.session_state.example_loaded = None
        
        # Load example data if selected
        example_data = {}
        if st.session_state.example_loaded:
            example_data = example_patients[st.session_state.example_loaded]
            st.info(f"Loaded: {st.session_state.example_loaded}")
        
        # Create input fields
        patient_data = {}
        
        with col1:
            st.subheader("Thông tin cơ bản")
            default_age = example_data.get('age', 58) if st.session_state.example_loaded else 58
            patient_data['age'] = st.number_input(
                "Tuổi (năm)", 
                min_value=20, max_value=100, value=default_age
            )
            patient_data['sex_1'] = st.selectbox(
                "Giới tính", 
                options=[0, 1], 
                format_func=lambda x: "Nữ" if x == 0 else "Nam",
                index=(example_data.get('sex', 1) if st.session_state.example_loaded else 1)
            )
            
            st.subheader("Nhịp tim & Huyết áp")
            default_thalach = example_data.get('thalach', 150) if st.session_state.example_loaded else 150
            patient_data['thalach'] = st.number_input(
                "Nhịp tim tối đa (thalach)", 
                min_value=60, max_value=220, value=default_thalach
            )
            # hr_ratio will be computed from age and thalach; keep editable for transparency
            default_hr_ratio = (default_thalach / max(1.0, (220.0 - float(default_age))))
            # Clamp into [0.0, 5.0] to satisfy widget bounds
            if default_hr_ratio < 0.0:
                default_hr_ratio = 0.0
            if default_hr_ratio > 5.0:
                default_hr_ratio = 5.0
            patient_data['hr_ratio'] = st.number_input(
                "Tỉ lệ nhịp tim (thalach/(220-age))", 
                min_value=0.0, max_value=5.0, value=default_hr_ratio, step=0.1
            )
            
            st.subheader("Gắng sức & ST depression")
            default_oldpeak = example_data.get('oldpeak', 0.0) if st.session_state.example_loaded else 0.0
            patient_data['oldpeak'] = st.number_input(
                "Độ chênh ST (oldpeak)", 
                min_value=0.0, max_value=10.0, value=default_oldpeak, step=0.1
            )
            patient_data['exang_0'] = st.selectbox(
                "Đau thắt ngực khi gắng sức (exang)", 
                options=[0, 1], 
                format_func=lambda x: "Không" if x == 1 else "Có",
                index=(0 if example_data.get('exang', 0)==1 else 1) if st.session_state.example_loaded else 1
            )
            patient_data['exang_1'] = 1 - patient_data['exang_0']
        
        with col2:
            st.subheader("Đau ngực & Mạch vành")
            patient_data['cp_3'] = st.selectbox(
                "Loại đau ngực (cp)", 
                options=[0, 1], 
                format_func=lambda x: "Điển hình" if x == 0 else "Không triệu chứng",
                index=(1 if example_data.get('cp', 0)==3 else 0) if st.session_state.example_loaded else 0
            )
            patient_data['ca_0.0'] = st.selectbox(
                "Số mạch vành lớn (ca)", 
                options=[0, 1], 
                format_func=lambda x: "0 mạch" if x == 1 else ">=1 mạch",
                index=(1 if example_data.get('ca', 0)==0 else 0) if st.session_state.example_loaded else 1
            )
            
            st.subheader("Thalassemia & Độ dốc")
            patient_data['thal_1.0'] = st.selectbox(
                "Thal = 1", 
                options=[0, 1], 
                format_func=lambda x: "Không" if x == 0 else "Có",
                index=(1 if example_data.get('thal', 3)==1 else 0) if st.session_state.example_loaded else 0
            )
            patient_data['thal_3.0'] = st.selectbox(
                "Thal = 3", 
                options=[0, 1], 
                format_func=lambda x: "Không" if x == 0 else "Có",
                index=(1 if example_data.get('thal', 3)==3 else 1) if st.session_state.example_loaded else 1
            )
            patient_data['slope_0'] = st.selectbox(
                "Slope = 0", 
                options=[0, 1], 
                format_func=lambda x: "Không" if x == 0 else "Có",
                index=(1 if example_data.get('slope', 1)==0 else 0) if st.session_state.example_loaded else 0
            )
            patient_data['slope_1'] = st.selectbox(
                "Slope = 1", 
                options=[0, 1], 
                format_func=lambda x: "Không" if x == 0 else "Có",
                index=(1 if example_data.get('slope', 1)==1 else 0) if st.session_state.example_loaded else 1
            )
        
        # Predict button
        submitted = st.form_submit_button("🔍 Dự đoán", type="primary", use_container_width=True)
        
        if submitted:
            # Prepare data for prediction
            feature_order = models['features']
            # Build raw input from the UI selections
            raw_input = {
                'age': patient_data['age'],
                'sex': patient_data['sex_1'],
                'cp': 3 if patient_data['cp_3']==1 else 0,
                'trestbps': None,  # not used in FE
                'chol': None,      # not used in FE
                'fbs': None,       # not used in FE
                'restecg': None,   # not used in FE
                'thalach': patient_data['thalach'],
                'exang': 0 if patient_data['exang_0']==1 else 1,
                'oldpeak': patient_data['oldpeak'],
                'slope': 0 if patient_data['slope_0']==1 else (1 if patient_data['slope_1']==1 else 2),
                'ca': 0 if patient_data['ca_0.0']==1 else 1,
                'thal': 1 if patient_data['thal_1.0']==1 else (3 if patient_data['thal_3.0']==1 else 2),
            }
            # Convert to FE features in the correct order
            X_pred = to_fe_features(raw_input, feature_order)
            
            # Make predictions
            predictions = {}
            probabilities = {}
            
            for name, model in [('KNN', models['knn']), ('Decision Tree', models['dt']), 
                              ('Naive Bayes', models['nb']), ('Ensemble', models['ensemble'])]:
                pred = model.predict(X_pred)[0]
                proba = model.predict_proba(X_pred)[0] if hasattr(model, 'predict_proba') else None
                predictions[name] = pred
                probabilities[name] = proba
            
            # Display results
            st.header("🔮 Kết quả dự đoán")
            
            # Individual model results
            col1, col2 = st.columns(2)
            
            with col1:
                for name in ['KNN', 'Decision Tree']:
                    pred = predictions[name]
                    proba = probabilities[name]
                    risk_score = proba[1] * 100 if proba is not None else None
                    
                    result_class = "positive-result" if pred == 1 else "negative-result"
                    status = "🔴 DƯƠNG TÍNH (Nguy cơ bệnh tim)" if pred == 1 else "🟢 ÂM TÍNH (Không bệnh tim)"
                    
                    st.markdown(f"""
                    <div class="prediction-box {result_class}">
                        <h4>{name}</h4>
                        <p><strong>{status}</strong></p>
                        {f'<p>Điểm rủi ro: {risk_score:.1f}%</p>' if risk_score else ''}
                    </div>
                    """, unsafe_allow_html=True)
            
            with col2:
                for name in ['Naive Bayes', 'Ensemble']:
                    pred = predictions[name]
                    proba = probabilities[name]
                    risk_score = proba[1] * 100 if proba is not None else None
                    
                    result_class = "positive-result" if pred == 1 else "negative-result"
                    status = "🔴 DƯƠNG TÍNH (Nguy cơ bệnh tim)" if pred == 1 else "🟢 ÂM TÍNH (Không bệnh tim)"
                    
                    st.markdown(f"""
                    <div class="prediction-box {result_class}">
                        <h4>{name}</h4>
                        <p><strong>{status}</strong></p>
                        {f'<p>Điểm rủi ro: {risk_score:.1f}%</p>' if risk_score else ''}
                    </div>
                    """, unsafe_allow_html=True)
            
            # Summary
            positive_votes = sum(1 for pred in predictions.values() if pred == 1)
            total_models = len(predictions)
            
            st.header("📊 Tổng hợp")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Số mô hình dự đoán dương tính", f"{positive_votes}/{total_models}")
            
            with col2:
                majority_result = "DƯƠNG TÍNH" if positive_votes > total_models // 2 else "ÂM TÍNH"
                st.metric("Đa số biểu quyết", majority_result)
            
            with col3:
                ensemble_confidence = max(probabilities['Ensemble']) * 100 if probabilities['Ensemble'] is not None else 0
                st.metric("Độ tin cậy của Ensemble", f"{ensemble_confidence:.1f}%")
            
            # Final recommendation
            if positive_votes > total_models // 2:
                st.error("⚠️ **KHUYẾN NGHỊ: Nên khám chuyên khoa tim mạch để đánh giá thêm**")
            else:
                st.success("✅ **KHUYẾN NGHỊ: Tiếp tục theo dõi sức khỏe định kỳ**")

if __name__ == "__main__":
    main()
