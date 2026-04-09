import pandas as pd
from sklearn.preprocessing import LabelEncoder

# Load dataset
dataset_path = "./dataset/ml_students_large_dataset.csv"
df = pd.read_csv(dataset_path)

# Display original data
print("Original Data:")
print(df)

# Apply label encoding
encoder = LabelEncoder()

df['Department_encoded'] = encoder.fit_transform(df['Department'])

# Display encoded data
print("\nData After Label Encoding:")
print(df)