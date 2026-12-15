
import feature_selection
import pca
import lda
import tsne
import umap_reduction
import autoencoder
import ica

def main():
    algorithms = [
        ("Feature Selection", feature_selection.run),
        ("PCA", pca.run),
        ("LDA", lda.run),
        ("t-SNE", tsne.run),
        ("UMAP", umap_reduction.run),
        ("Autoencoder", autoencoder.run),
        ("ICA", ica.run)
    ]

    for name, function in algorithms:
        print("\n" + "=" * 50)
        print("Running:", name)
        print("=" * 50)

        try:
            function()
        except Exception as error:
            print("Error in", name, ":", error)

    print("\nAssignment execution finished.")

if __name__ == "__main__":
    main()
