import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# 1. Load the Dataset (Replace 'Mall_Customers.csv' with your file)
# If you don't have it, you can find it on Kaggle easily.
df = pd.read_csv('Mall_Customers.csv')

# 2. Exploratory Data Analysis (EDA)
print(df.head())
print(df.describe())

# 3. Feature Selection
# We usually use Annual Income (k$) and Spending Score (1-100)
X = df.iloc[:, [3, 4]].values

# 4. Feature Scaling (Crucial for K-Means!)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 5. The "Elbow Method" to find the optimal number of clusters (K)
wcss = []
for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

plt.plot(range(1, 11), wcss, marker='o')
plt.title('The Elbow Method')
plt.xlabel('Number of clusters')
plt.ylabel('WCSS')
plt.show()

# 6. Training the K-Means model (Assume Elbow is at 5)
kmeans = KMeans(n_clusters=5, init='k-means++', random_state=42)
y_kmeans = kmeans.fit_predict(X_scaled)

# 7. Visualizing the Clusters
plt.figure(figsize=(10, 7))
sns.scatterplot(x=X_scaled[y_kmeans == 0, 0], y=X_scaled[y_kmeans == 0, 1], label='Careful (High Income, Low Spend)')
sns.scatterplot(x=X_scaled[y_kmeans == 1, 0], y=X_scaled[y_kmeans == 1, 1], label='Standard (Average)')
sns.scatterplot(x=X_scaled[y_kmeans == 2, 0], y=X_scaled[y_kmeans == 2, 1], label='Target (High Income, High Spend)')
sns.scatterplot(x=X_scaled[y_kmeans == 3, 0], y=X_scaled[y_kmeans == 3, 1], label='Spendthrift (Low Income, High Spend)')
sns.scatterplot(x=X_scaled[y_kmeans == 4, 0], y=X_scaled[y_kmeans == 4, 1], label='Sensible (Low Income, Low Spend)')

plt.title('E-commerce Customer Segments')
plt.xlabel('Annual Income (Scaled)')
plt.ylabel('Spending Score (Scaled)')
plt.legend()
plt.show()