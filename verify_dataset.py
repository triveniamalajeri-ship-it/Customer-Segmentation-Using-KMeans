import pandas as pd

# Load the dataset
df = pd.read_csv("dataset/Mall_Customers.csv")

# Display first 5 rows
print(df.head())

# Display rows and columns
print("\nShape:", df.shape)

# Display column names
print("\nColumns:")
print(df.columns)

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())