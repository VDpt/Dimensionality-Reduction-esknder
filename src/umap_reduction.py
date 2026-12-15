
import umap
from common import load_data, scale_data, save_results, save_plot

def run():
    X, y = load_data()
    X_scaled = scale_data(X)

    model = umap.UMAP(
        n_components=2,
        n_neighbors=15,
        min_dist=0.1,
        random_state=42
    )

    reduced = model.fit_transform(X_scaled)

    print("UMAP Results")
    print("Reduced shape:", reduced.shape)

    save_results(
        reduced,
        "umap_results.csv",
        ["UMAP1", "UMAP2"]
    )

    save_plot(
        reduced, y,
        "UMAP Visualization",
        "umap.png"
    )

if __name__ == "__main__":
    run()
