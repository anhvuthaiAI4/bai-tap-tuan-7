import numpy as np

x = np.array([2.0, 1.0, 3.0])
w = np.array([0.5, -1.0, 0.2])
b = 0.3

z = np.dot(w, x) + b
relu = max(0.0, float(z))
sigmoid = 1 / (1 + np.exp(-z))

print(round(float(z), 2), round(relu, 2), round(float(sigmoid), 3))
