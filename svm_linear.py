import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
import numpy as np
df=pd.read_csv("./dataset/customer_buy_large_dataset.csv")
x=df[['Age','Salary']].values
y=df['Buy'].values
x_train,x_test,y_train,y_test=train_test_split(x,y,train_size=0.3,random_state=42)
model=SVC(kernel='linear')
model.fit(x_train,y_train)
plt.scatter(x[:,0],x[:,1],c=y,cmap='bwr',edgecolors='k')
w=model.coef_[0]
b=model.intercept_[0]
x_values=np.linspace(x[:,0].min(),x[:,0].max(),100)
y_values=-(w[0] * x_values + b)/w[1]
plt.plot(x_values,y_values,'k-',label="Hyperplane")
margin=1/np.sqrt(np.sum(w**2))
y_values_down=y_values - margin
y_values_up=y_values + margin
plt.plot(x_values, y_values_down, 'k--')
plt.plot(x_values, y_values_up, 'k--')
plt.xlabel("Age")
plt.ylabel("Salary")
plt.title("SVM Hyperplane Visualization")
plt.legend()
plt.show()