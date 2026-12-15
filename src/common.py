
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PLOTS = ROOT / "results" / "plots"
OUTPUTS = ROOT / "results" / "outputs"

for folder in [DATA, PLOTS, OUTPUTS]:
    folder.mkdir(parents=True, exist_ok=True)

def load_data():
    iris = load_iris(as_frame=True)
    X = iris.data
    y = iris.target

    df = X.copy()
    df["target"] = y
    df["species"] = y.map(dict(enumerate(iris.target_names)))
    df.to_csv(DATA / "iris.csv", index=False)

    return X, y

def scale_data(X):
    scaler = StandardScaler()
    return scaler.fit_transform(X)

def save_results(data, filename, columns):
    df = pd.DataFrame(data, columns=columns)
    df.to_csv(OUTPUTS / filename, index=False)
    print("Saved:", filename)

def save_plot(data, y, title, filename):
    plt.figure(figsize=(8, 6))
    plt.scatter(data[:, 0], data[:, 1], c=y, cmap="viridis")
    plt.title(title)
    plt.xlabel("Component 1")
    plt.ylabel("Component 2")
    plt.colorbar(label="Iris class")
    plt.tight_layout()
    plt.savefig(PLOTS / filename)
    plt.close()
    print("Plot saved:", filename)
