import numpy as np
import pandas as pd

df = pd.read_csv("data/diem_thi.csv")
x, y = df["gio_hoc"].to_numpy(), df["diem"].to_numpy()
w, b, lr = 0.0, 0.0, 0.01

for epoch in range(2000):
    err = (w * x + b) - y
    w -= lr * 2 * np.mean(err * x)
    b -= lr * 2 * np.mean(err)
    if epoch % 500 == 0:
        print("epoch", epoch, "MSE =", round(float(np.mean(err ** 2)), 3))

print("w =", round(float(w), 3), " b =", round(float(b), 3))
