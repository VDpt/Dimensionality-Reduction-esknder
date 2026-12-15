
from sklearn.decomposition import PCA
from common import load_data, scale_data, save_results, save_plot

def run():
    X, y = load_data()
    X_scaled = scale_data(X)

    pca = PCA(n_components=2)
    reduced = pca.fit_transform(X_scaled)

    print("PCA Results")
    print("Explained Variance:",
          pca.explained_variance_ratio_)
    print("Total Variance:",
          sum(pca.explained_variance_ratio_))

    save_results(
        reduced,
        "pca_results.csv",
        ["PC1", "PC2"]
    )

    save_plot(
        reduced, y,
        "Principal Component Analysis",
        "pca.png"
    )

if __name__ == "__main__":
    run()
