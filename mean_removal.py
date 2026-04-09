import pandas as pd
from sklearn.preprocessing import StandardScaler
dataset_path = "./dataset/ml_students_large_dataset.csv"
df=pd.read_csv(dataset_path)
print("Original Data:")
print(df)
features=['Age','Salary']
scaler=StandardScaler()
result=scaler.fit_transform(df[features])
result_df=pd.DataFrame(result,columns=features)
print("result after mean removal")
print(result_df)
