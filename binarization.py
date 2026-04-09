import pandas as pd
from sklearn.preprocessing import Binarizer
dataset_path="./dataset/ml_students_large_dataset.csv"
df=pd.read_csv(dataset_path)
print("Original data")
print(df)
features=['Age','Salary']
binarizer=Binarizer(threshold=60000)
result=binarizer.fit_transform(df[features])
result_df=pd.DataFrame(result,columns=features)
print("Resulting Data")
print(result_df)