import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

def load_data(path):
    return pd.read_csv(path)

def plot_churn_distribution(df):
    sns.countplot(x="Churn", data=df)
    plt.title("Churn Dağılımı")
    plt.show()
    print(df["Churn"].value_counts(normalize=True))

def plot_numeric_distributions(df, num_cols):
    df[num_cols].hist(bins=20, figsize=(12, 6))
    plt.tight_layout()
    plt.show()
