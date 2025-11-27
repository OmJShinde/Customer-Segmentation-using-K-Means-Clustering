📊 Customer Segmentation using K-Means Clustering

This project performs Customer Segmentation using K-Means Clustering on the Mall Customers dataset.
The goal is to group customers based on Age, Annual Income, and Spending Score to understand customer behaviour and help businesses make data-driven decisions.

📁 Dataset

File: Mall_Customers.csv
Contains 200 customers with features:

CustomerID

Gender

Age

Annual Income (k$)

Spending Score (1–100)

🚀 Project Workflow
1️⃣ Exploratory Data Analysis (EDA)

Display dataset structure

Summary statistics

Missing value check

Dataset Preview


Distribution of Features


2️⃣ Feature Selection

Selected features for clustering:

Age

Annual Income (k$)

Spending Score (1–100)

These are scaled using StandardScaler for uniform clustering.

3️⃣ Finding Optimal k (Elbow Method)

Used WCSS scores and KneeLocator to automatically find the best number of clusters.

4️⃣ Cluster Validation (Silhouette Score)

Evaluated quality of clusters for k = 2 to 10.

5️⃣ Applying K-Means

Final clustering with k = 4 based on the methods above.
Cluster means are shown in the console output.

6️⃣ Visualizations
🔹 Income vs Spending vs Age

Scatter plot showing customer distribution:

🔹 PCA 2D Visualization

Dimensionality reduction to 2 components for clear visualization:

🛠 Technologies Used

Python

Pandas

NumPy

Matplotlib

Seaborn

Scikit-Learn

KneeLocator

PCA (Dimensionality Reduction)

▶️ Running the Project
pip install pandas numpy matplotlib seaborn scikit-learn kneed
python main.py


Ensure Mall_Customers.csv is inside the project folder.

📌 Conclusion

This project demonstrates a complete machine learning workflow:
✔ Data Cleaning
✔ EDA
✔ Feature Scaling
✔ Optimal Cluster Selection
✔ K-Means Clustering
✔ Visualization & Insights

A powerful segmentation approach useful for marketing and customer analytics.
