from sklearn.datasets import make_classification
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

# 1. Tạo dữ liệu và chia Train / Test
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

# 2. Mô hình quá đơn giản -> Underfitting (High Bias)
underfit_model = DecisionTreeClassifier(max_depth=1, random_state=42)
underfit_model.fit(X_train, y_train)
print("=== Underfitting (max_depth=1) ===")
print("Train Accuracy:", accuracy_score(y_train, underfit_model.predict(X_train)))
print("Test Accuracy :", accuracy_score(y_test, underfit_model.predict(X_test)))

# 3. Mô hình quá phức tạp -> Overfitting (High Variance)
overfit_model = DecisionTreeClassifier(max_depth=None, random_state=42)
overfit_model.fit(X_train, y_train)
print("\n=== Overfitting (max_depth=None) ===")
print("Train Accuracy:", accuracy_score(y_train, overfit_model.predict(X_train)))
print("Test Accuracy :", accuracy_score(y_test, overfit_model.predict(X_test)))