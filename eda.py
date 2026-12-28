"""Member 1: EDA on the training set only."""
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

df = pd.read_csv("data/train.csv")
Path("plots").mkdir(exist_ok=True)
print(df.shape, df.describe().T, df.isna().mean().round(2),
      df["target"].value_counts(normalize=True), sep="\n\n")

df[["age", "trestbps", "chol", "thalach", "oldpeak"]].hist(figsize=(10, 6), bins=25)
plt.tight_layout(); plt.savefig("plots/distributions.png"); plt.close()

plt.figure(figsize=(10, 8))
sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.tight_layout(); plt.savefig("plots/correlations.png"); plt.close()

sns.countplot(data=df, x="cp", hue="target")
plt.savefig("plots/chest_pain_vs_target.png"); plt.close()
