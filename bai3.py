from sklearn.datasets import make_classification
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV, train_test_split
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

# Định nghĩa lưới tham số cần tìm
param_grid = {
    "max_depth": [2, 3, 4, 5, None],
    "min_samples_split": [2, 5, 10],
    "criterion": ["gini", "entropy"],
}

grid_search = GridSearchCV(
    estimator=DecisionTreeClassifier(random_state=42),
    param_grid=param_grid,
    cv=5,
    scoring="accuracy",
)
grid_search.fit(X_train, y_train)

print("Tham số tốt nhất:", grid_search.best_params_)
print(f"Điểm CV tốt nhất: {grid_search.best_score_:.4f}")

best_model = grid_search.best_estimator_
print(
    f"Test Accuracy   : {accuracy_score(y_test, best_model.predict(X_test)):.4f}"
)