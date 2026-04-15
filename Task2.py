import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

df = pd.read_csv(r"C:\Users\shrus\Downloads\Mall_Customers.csv")    

df.rename(columns={
    'Annual Income (k$)': 'Income',
    'Spending Score (1-100)': 'SpendingScore'
}, inplace=True)

features = df[['Age', 'Income', 'SpendingScore']]

scaler = StandardScaler()
scaled_features = scaler.fit_transform(features)

wcss = []
for k in range(1, 11):
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(scaled_features)
    wcss.append(kmeans.inertia_)

plt.figure(figsize=(8,5))
plt.plot(range(1,11), wcss, marker='o')
plt.xlabel('Number of clusters (k)')
plt.ylabel('WCSS')
plt.show()

kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
clusters = kmeans.fit_predict(scaled_features)

df['Cluster'] = clusters

plt.figure(figsize=(8,6))
sns.scatterplot(x=df['Income'], y=df['SpendingScore'], hue=df['Cluster'], palette='Set1')
plt.show()

profile = df.groupby('Cluster')[['Age','Income','SpendingScore']].mean()
print(profile)

df.to_csv("customers_with_clusters.csv", index=False)

for i in range(5):
    segment = df[df['Cluster'] == i]
    avg_age = segment['Age'].mean()
    avg_income = segment['Income'].mean()
    avg_spend = segment['SpendingScore'].mean()

    print(f"Segment {i}")
    print(f"Average Age: {avg_age:.1f}")
    print(f"Average Income: {avg_income:.1f}")
    print(f"Average Spending Score: {avg_spend:.1f}")

    if avg_spend > 70:
        action = "Target with premium products and loyalty programs."
    elif avg_spend < 40:
        action = "Attract with discounts and offers."
    else:
        action = "Engage with regular promotions and advertisements."

    print("Marketing Action:", action)
    print("-"*40)