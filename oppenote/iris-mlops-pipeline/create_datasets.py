"""
Create iris datasets with proper timezone-naive timestamps for Feast
"""
import pandas as pd
import numpy as np
from sklearn.datasets import load_iris
from datetime import datetime, timedelta

print("🌸 Creating Iris Classification Datasets\n")

# Load iris dataset
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['target'] = iris.target
df['species'] = df['target'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})

# Create customer_id as entity
df['customer_id'] = range(1, len(df) + 1)

# IMPORTANT: Create timezone-NAIVE timestamps
base_time = datetime.now()
df['event_timestamp'] = [
    base_time - timedelta(days=np.random.randint(0, 30)) 
    for _ in range(len(df))
]

# Dataset 1: First 10 rows (Training)
df_train = df.head(10).copy()
df_train.to_csv('data/raw/iris_train.csv', index=False)
df_train.to_parquet('data/raw/iris_train.parquet', index=False)
print(f"✅ Training set created: {df_train.shape}")
print(f"   Species: {df_train['species'].value_counts().to_dict()}")
print(f"   Timestamp type: {df_train['event_timestamp'].dtype}")

# Dataset 2: Next 10 rows (Testing)  
df_test = df.iloc[10:20].copy()
df_test.to_csv('data/raw/iris_test.csv', index=False)
df_test.to_parquet('data/raw/iris_test.parquet', index=False)
print(f"\n✅ Test set created: {df_test.shape}")
print(f"   Species: {df_test['species'].value_counts().to_dict()}")
print(f"   Timestamp type: {df_test['event_timestamp'].dtype}")

print("\n✅ All datasets created successfully!")
print(f"   Files: CSV + Parquet in data/raw/")
print(f"   Note: All timestamps are timezone-NAIVE for Feast compatibility")

