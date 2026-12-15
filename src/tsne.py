
from sklearn.manifold import TSNE
from common import load_data, scale_data, save_results, save_plot

def run():
    X, y = load_data()
    X_scaled = scale_data(X)

    model = TSNE(
        n_components=2,
        perplexity=30,
        learning_rate="auto",
        init="pca",
        random_state=42
    )

    reduced = model.fit_transform(X_scaled)

    print("t-SNE Results")
    print("KL Divergence:", model.kl_divergence_)

    save_results(
        reduced,
        "tsne_results.csv",
        ["Dimension1", "Dimension2"]
    )

    save_plot(
        reduced, y,
        "t-SNE Visualization",
        "tsne.png"
    )

if __name__ == "__main__":
    run()
