
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import fetch_california_housing

# Load dataset
df = fetch_california_housing(as_frame=True).frame

# 1. Target distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["MedHouseVal"], bins=40, kde=True)
plt.title("House Price Distribution")
plt.xlabel("Median House Value ($100,000)")
plt.show()

# 2. Correlation heatmap
plt.figure(figsize=(10, 7))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Feature Correlation Heatmap")
plt.show()

# 3. Income vs House Price
plt.figure(figsize=(8, 5))
sns.scatterplot(
    data=df.sample(2000, random_state=42),
    x="MedInc",
    y="MedHouseVal",
    alpha=0.5
)
plt.title("Median Income vs House Price")
plt.show()
