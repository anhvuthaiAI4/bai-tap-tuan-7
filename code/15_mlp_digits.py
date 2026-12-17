from sklearn.datasets import load_digits
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

X, y = load_digits(return_X_y=True)
X = X / 16.0
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.25, random_state=0, stratify=y
)

print("So mau:", len(X), "| dac trung:", X.shape[1], "| lop:", len(set(y)))
mlp = MLPClassifier((64, 32), max_iter=500, random_state=0).fit(X_tr, y_tr)
print("Train acc:", round(float(mlp.score(X_tr, y_tr)), 3))
print("Test acc:", round(float(accuracy_score(y_te, mlp.predict(X_te))), 3))
