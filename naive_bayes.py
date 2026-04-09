import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
import numpy as np
df = pd.read_csv("./dataset/customer_buy_large_dataset.csv")
x=df[['Age','Salary']].values
y=df['Buy'].values
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.3,random_state=42)
model=GaussianNB()
model.fit(x_train,y_train)
x_min,x_max=x[:,0].min() - 2,x[:,0].max() + 2
y_min,y_max=x[:,1].min() - 2000,x[:,1].max() + 2000
xx,yy=np.meshgrid(np.arange(x_min,x_max,0.5),np.arange(y_min,y_max,500))
z=model.predict(np.c_[xx.ravel(),yy.ravel()])
z=z.reshape(xx.shape)
plt.contourf(xx,yy,z,alpha=0.3,cmap='bwr')
plt.scatter(x[:,0],x[:,1],c=y,cmap='bwr',edgecolors='k')
plt.xlabel("Age")
plt.ylabel("Salary")
plt.title("Naive Bayes Decision Boundary")

plt.show()