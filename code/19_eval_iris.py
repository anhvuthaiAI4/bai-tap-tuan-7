from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

iris = load_iris()
X, y = iris.data, iris.target
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

sc = StandardScaler().fit(X_tr)
mlp = MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=2000, random_state=0).fit(
    sc.transform(X_tr), y_tr
)

pred = mlp.predict(sc.transform(X_te))
print("Accuracy:", round(float(accuracy_score(y_te, pred)), 3))
print(confusion_matrix(y_te, pred))
print(classification_report(y_te, pred, target_names=iris.target_names))
