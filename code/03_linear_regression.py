import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/diem_thi.csv")
X, y = df[["gio_hoc", "so_buoi_vang"]], df["diem"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=0)

model = LinearRegression().fit(X_tr, y_tr)
print("He so:", model.coef_.round(2), "Chan:", round(float(model.intercept_), 2))

pred = model.predict(X_te)
print(
    "RMSE:",
    round(float(mean_squared_error(y_te, pred) ** 0.5), 2),
    "| R2:",
    round(float(r2_score(y_te, pred)), 3),
)

moi = pd.DataFrame([[6, 1]], columns=X.columns)
print("Du doan diem:", model.predict(moi).round(2))
