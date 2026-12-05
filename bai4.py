from sklearn.datasets import load_wine
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# Bước 1: Tải dữ liệu 'wine'
wine = load_wine()
X, y = wine.data, wine.target

# Bước 2: Chia dữ liệu thành Train và Test set (80% / 20%)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Bước 3: Chuẩn hóa dữ liệu với StandardScaler (fit trên Train, transform cả Train & Test)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Bước 4 & 5: Khởi tạo SVC và dùng GridSearchCV tìm tham số tốt nhất trên tập Train
param_grid = {
    "C": [0.1, 1, 10, 100],
    "kernel": ["linear", "rbf", "poly"],
    "gamma": ["scale", "auto"],
}

grid_search = GridSearchCV(
    estimator=SVC(random_state=42),
    param_grid=param_grid,
    cv=5,
    scoring="accuracy",
)

# Bước 6: Huấn luyện (GridSearchCV tự động refit mô hình tốt nhất trên toàn bộ tập Train)
grid_search.fit(X_train_scaled, y_train)

print("Tham số tốt nhất tìm được:", grid_search.best_params_)
print(f"Điểm CV tốt nhất trên Train: {grid_search.best_score_:.4f}")

# Bước 7: Dự đoán trên tập Test và in ra classification_report
best_svc = grid_search.best_estimator_
y_pred = best_svc.predict(X_test_scaled)

print(f"\nĐộ chính xác trên tập Test: {accuracy_score(y_test, y_pred):.4f}")
print("\nBáo cáo phân loại (Classification Report):")
print(classification_report(y_test, y_pred, target_names=wine.target_names))