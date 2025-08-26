
import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
import os

# ==================================
# 1. 모델 학습 및 저장 (최초 1회 실행)
# ==================================
def train_and_save_model():
    MODEL_PATH = 'model.pkl'
    if not os.path.exists(MODEL_PATH):
        print("모델 학습을 시작합니다...")
        housing = fetch_california_housing()
        X = housing.data
        y = housing.target

        X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42)

        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)

        joblib.dump(model, MODEL_PATH)
        print(f"모델을 {MODEL_PATH}에 저장했습니다.")
    else:
        print(f"{MODEL_PATH} 모델이 이미 존재합니다. 학습을 건너뜁니다.")

# ==================================
# 2. Flask 앱 설정
# ==================================
app = Flask(__name__)

# 모델 로드
try:
    model = joblib.load('model.pkl')
    print("모델을 성공적으로 로드했습니다.")
except FileNotFoundError:
    model = None
    print("저장된 모델 파일이 없습니다. 예측 기능을 사용하려면 먼저 모델을 학습시켜야 합니다.")

# 특성 이름 (예측 시 사용)
feature_names = [
    'MedInc', 'HouseAge', 'AveRooms', 'AveBedrms',
    'Population', 'AveOccup', 'Latitude', 'Longitude'
]

# ==================================
# 3. 라우트(Routes) 설정
# ==================================
@app.route('/')
def home():
    """홈페이지 렌더링"""
    return render_template('index.html')

@app.route('/about')
def about():
    """About 페이지 렌더링"""
    return render_template('about.html')

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    """예측 페이지 렌더링 및 예측 처리"""
    if request.method == 'POST':
        if not model:
            return jsonify({'error': '모델이 로드되지 않았습니다.'}), 500

        try:
            # 폼에서 데이터 추출 및 float으로 변환
            features = [float(request.form[name]) for name in feature_names]
            
            # 모델 예측
            prediction_value = model.predict([features])[0]
            
            # 10만 달러 단위이므로 실제 가격으로 변환
            predicted_price = round(prediction_value * 100000)

            return render_template('predict.html', prediction=predicted_price, form_data=request.form)

        except Exception as e:
            return render_template('predict.html', error=str(e), form_data=request.form)

    return render_template('predict.html', prediction=None, form_data={})

# ==================================
# 4. 앱 실행
# ==================================
if __name__ == '__main__':
    train_and_save_model()
    app.run(debug=True)
