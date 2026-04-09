import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import seaborn as sns
from sklearn.metrics import confusion_matrix,accuracy_score
from sklearn.metrics import classification_report
# Load dataset
df = pd.read_csv("./dataset/customer_buy_large_dataset.csv")
X = df[['Age','Salary']].values
y = df['Buy'].values
# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)
# Train model
model = LogisticRegression()
model.fit(X_train, y_train)
y_pred=model.predict(X_test)
cm=confusion_matrix(y_test,y_pred)
print("Confusion Matrix:")
print(cm)
print("Accuracy:",accuracy_score(y_test,y_pred))
print("Performance Report")
print(classification_report(y_test,y_pred))
# Create mesh grid
x_min, x_max = X[:,0].min()-2, X[:,0].max()+2
y_min, y_max = X[:,1].min()-2000, X[:,1].max()+2000

xx, yy = np.meshgrid(
    np.arange(x_min, x_max, 0.5),
    np.arange(y_min, y_max, 500)
)
# Predict region
Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)
plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
# Plot decision region
plt.contourf(xx, yy, Z, alpha=0.3, cmap='bwr')
# Plot actual data points
plt.scatter(X[:,0], X[:,1], c=y, cmap='bwr', edgecolors='k')
plt.xlabel("Age")
plt.ylabel("Salary")
plt.title("Logistic Regression Decision Regions")
plt.subplot(1,2,2)
sns.heatmap(cm,annot=True,fmt='d',cmap='Blues',xticklabels=['Predicted 0','Predicted 1'],yticklabels=['Actual 0','Actual 1'])
plt.title("Confusion matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.tight_layout()
plt.show()