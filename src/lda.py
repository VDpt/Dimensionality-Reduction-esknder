
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from common import load_data, scale_data, save_results, save_plot

def run():
    X, y = load_data()
    X_scaled = scale_data(X)

    lda = LinearDiscriminantAnalysis(n_components=2)
    reduced = lda.fit_transform(X_scaled, y)

    print("LDA Results")
    print("Explained Variance:",
          lda.explained_variance_ratio_)

    save_results(
        reduced,
        "lda_results.csv",
        ["LD1", "LD2"]
    )

    save_plot(
        reduced, y,
        "Linear Discriminant Analysis",
        "lda.png"
    )

if __name__ == "__main__":
    run()
