from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

X, y = load_iris(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

sc = StandardScaler().fit(X_tr)
mlp = MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=2000, random_state=0)
mlp.fit(sc.transform(X_tr), y_tr)
print("MLP accuracy:", round(float(mlp.score(sc.transform(X_te), y_te)), 3))
