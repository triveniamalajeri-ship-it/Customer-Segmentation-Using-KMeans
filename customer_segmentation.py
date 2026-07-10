import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("dataset/Mall_Customers.csv")

# Display first 5 rows
print("First 5 Rows:")
print(df.head())


# Display last 5 rows
print("\nLast 5 Rows:")
print(df.tail())

# Shape
print("\nShape of Dataset:")
print(df.shape)

# Column Names
print("\nColumn Names:")
print(df.columns)

# Dataset Information
print("\nDataset Information:")
print(df.info())

# Missing Values
print("\nMissing Values:")
print(df.isnull().sum())

# Statistical Summary
print("\nStatistical Summary:")
print(df.describe())
plt.figure(figsize=(8,5))
plt.hist(df["Age"], bins=20)
plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Number of Customers")
plt.show()
plt.figure(figsize=(8,5))
plt.hist(df["Annual Income (k$)"], bins=20)
plt.title("Annual Income Distribution")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Number of Customers")
plt.show()
plt.figure(figsize=(8,5))
plt.hist(df["Spending Score (1-100)"], bins=20)
plt.title("Spending Score Distribution")
plt.xlabel("Spending Score")
plt.ylabel("Number of Customers")
plt.show()
plt.figure(figsize=(6,4))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()
# Select features for clustering
X = df[['Annual Income (k$)', 'Spending Score (1-100)']]

print(X.head())
from sklearn.preprocessing import StandardScaler

# Create a scaler object
scaler = StandardScaler()

# Scale the selected features
X_scaled = scaler.fit_transform(X)

# Display first 5 scaled values
print("Scaled Data:")
print(X_scaled[:5])
from sklearn.cluster import KMeans

wcss = []

for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, random_state=42)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

# Plot the Elbow Method
plt.figure(figsize=(8,5))
plt.plot(range(1, 11), wcss, marker='o')
plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.grid(True)
plt.show()
# Train the K-Means model
kmeans = KMeans(n_clusters=5, random_state=42)

# Predict cluster labels
df['Cluster'] = kmeans.fit_predict(X_scaled)

# Display first few rows
print(df.head())
plt.figure(figsize=(8,6))

plt.scatter(
    df['Annual Income (k$)'],
    df['Spending Score (1-100)'],
    c=df['Cluster'],
    cmap='viridis',
    s=80
)

plt.title("Customer Segments")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.colorbar(label="Cluster")
plt.show()
# ==========================
# STEP 14: Evaluate the Model
# ==========================

from sklearn.metrics import silhouette_score

score = silhouette_score(X_scaled, df["Cluster"])

print("\nSilhouette Score:", score)
# Save the clustered dataset
df.to_csv("customer_segments.csv", index=False)

print("Customer segments saved successfully!")