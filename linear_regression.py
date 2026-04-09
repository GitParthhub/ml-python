import pandas as pd
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
dataset_path="./dataset/linear_regression_house_prices.csv"
df=pd.read_csv(dataset_path)
print("Dataset:")
print(df)
x=df[['Area']]
y=df['Price']
model=LinearRegression()
model.fit(x,y)
predicted_prices=model.predict(x)
plt.scatter(x,y,color='blue',label='Actual Price')
plt.plot(x,predicted_prices,color='blue',label='Predicted Price')
plt.xlabel('Area')
plt.ylabel('Price')
plt.title('Area Vs Price')
plt.legend()
plt.show()