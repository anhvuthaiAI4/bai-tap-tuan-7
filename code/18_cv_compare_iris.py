from sklearn.datasets import load_iris
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

X, y = load_iris(return_X_y=True)
sc = StandardScaler().fit(X)
X_scaled = sc.transform(X)

models = {
    "Cay quyet dinh": DecisionTreeClassifier(max_depth=3, random_state=0),
    "k-NN": KNeighborsClassifier(n_neighbors=5),
    "MLP": MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=2000, random_state=0),
}

for name, m in models.items():
    s = cross_val_score(m, X_scaled, y, cv=5)
    print(f"{name:15s} {s.mean():.3f} +- {s.std():.3f}")
