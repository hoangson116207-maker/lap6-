import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.tree import DecisionTreeClassifier

X, y = make_classification(
    n_samples=400,
    n_features=10,
    n_informative=5,
    n_redundant=2,
    random_state=42,
)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Khởi tạo mô hình và chạy 5-Fold Cross-Validation
model = DecisionTreeClassifier(max_depth=4, random_state=42)
cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy")

print("Điểm từng fold (5-fold):", np.round(cv_scores, 4))
print(f"Độ chính xác trung bình: {cv_scores.mean():.4f}")
print(f"Độ lệch chuẩn (std)    : {cv_scores.std():.4f}")