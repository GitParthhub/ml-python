import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import MeanShift
df=pd.read_csv("./dataset/customer_buy_large_dataset.csv")
x=df[['Age','Salary']].values
model=MeanShift()
clusters=model.fit_predict(x)
plt.scatter(x[:,0],x[:,1],c=clusters,cmap='rainbow')
plt.xlabel("Age")
plt.ylabel("Salary")
plt.title("Mean Shift Clustering")
plt.show()