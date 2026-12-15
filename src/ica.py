
from sklearn.decomposition import FastICA
from common import load_data, scale_data, save_results, save_plot

def run():
    X, y = load_data()
    X_scaled = scale_data(X)

    ica = FastICA(
        n_components=2,
        random_state=42,
        max_iter=2000,
        whiten="unit-variance"
    )

    reduced = ica.fit_transform(X_scaled)

    print("ICA Results")
    print("Iterations:", ica.n_iter_)

    save_results(
        reduced,
        "ica_results.csv",
        ["IC1", "IC2"]
    )

    save_plot(
        reduced, y,
        "Independent Component Analysis",
        "ica.png"
    )

if __name__ == "__main__":
    run()
