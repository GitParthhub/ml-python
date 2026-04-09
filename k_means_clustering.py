import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans  
df=pd.read_csv("./dataset/customer_buy_large_dataset.csv")
x=df[['Age','Salary']].values
model=KMeans(n_clusters=3)
clusters=model.fit_predict(x)
plt.scatter(x[:,0],x[:,1],c=clusters,cmap='rainbow')
plt.xlabel("Age")
plt.ylabel("Salary")
plt.title("K-Means Clustering") 
plt.show()