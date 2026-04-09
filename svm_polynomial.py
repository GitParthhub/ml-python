import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

# Load dataset
df = pd.read_csv("./dataset/customer_buy_large_dataset.csv")

X = df[['Age','Salary']].values
y = df['Buy'].values

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# Train Non-Linear SVM (RBF kernel)
model = SVC(kernel='rbf', gamma='scale')
model.fit(X_train, y_train)

# Create grid for decision region
x_min, x_max = X[:,0].min()-2, X[:,0].max()+2
y_min, y_max = X[:,1].min()-2000, X[:,1].max()+2000

xx, yy = np.meshgrid(
    np.arange(x_min, x_max, 0.5),
    np.arange(y_min, y_max, 500)
)

# Predict region
Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

# Plot decision regions
plt.contourf(xx, yy, Z, alpha=0.3, cmap='bwr')

# Plot actual data points
plt.scatter(X[:,0], X[:,1], c=y, cmap='bwr', edgecolors='k')

# Highlight support vectors
plt.scatter(
    model.support_vectors_[:,0],
    model.support_vectors_[:,1],
    s=100,
    facecolors='none',
    edgecolors='black',
    label="Support Vectors"
)

plt.xlabel("Age")
plt.ylabel("Salary")
plt.title("Non-Linear SVM Decision Boundary (RBF Kernel)")
plt.legend()

plt.show()