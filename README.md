
# Dimensionality Reduction Using Machine Learning

## Student Information

| Field | Information |
|---|---|
| Student Name | Esknder Mulugeta |
| Student ID | 0720/16 |
| Course | Machine Learning |
| Assignment Title | Dimensionality Reduction |
| Programming Language | Python |
| Assignment Type | Individual Assignment |

---

## 1. Project Description

Dimensionality Reduction is a machine learning technique
used to reduce the number of features in a dataset while
preserving important information.

This project demonstrates feature selection and six
feature extraction algorithms using the Iris dataset.

## 2. Project Objectives

- Understand dimensionality reduction.
- Explain how dimensionality reduction works.
- Demonstrate feature selection techniques.
- Implement different feature extraction algorithms.
- Visualize reduced datasets using Python.

## 3. Implemented Techniques

### Feature Selection
1. Filter Methods
2. Wrapper Methods
3. Embedded Methods

### Feature Extraction
1. Principal Component Analysis (PCA)
2. Linear Discriminant Analysis (LDA)
3. t-Distributed Stochastic Neighbor Embedding (t-SNE)
4. Uniform Manifold Approximation and Projection (UMAP)
5. Autoencoder
6. Independent Component Analysis (ICA)

## 4. Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- TensorFlow / Keras
- UMAP

## 5. Dataset

Dataset: Iris Dataset

The Iris dataset contains:
- 150 flower samples
- 4 numerical features
- 3 flower classes

Features:
- Sepal Length
- Sepal Width
- Petal Length
- Petal Width

The dataset is loaded using Scikit-learn and saved
automatically as data/iris.csv.

## 6. Project Structure

```text
Dimensionality_Reduction_Assignment/
│
├── data/
│   └── iris.csv
│
├── src/
│   ├── common.py
│   ├── feature_selection.py
│   ├── pca.py
│   ├── lda.py
│   ├── tsne.py
│   ├── umap_reduction.py
│   ├── autoencoder.py
│   ├── ica.py
│   └── main.py
│
├── docs/
│   ├── 01_introduction.txt
│   ├── 02_how_it_works.txt
│   ├── 03_feature_selection.txt
│   ├── 04_feature_extraction.txt
│   └── 05_conclusion.txt
│
├── results/
│   ├── plots/
│   └── outputs/
│
├── requirements.txt
├── README.md
└── .gitignore
```

## 7. Installation

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment on Windows:

```bash
.venv\Scripts\activate
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

## 8. Running the Project

Run all algorithms:

```bash
python src/main.py
```

Individual algorithms can also be executed:

```bash
python src/pca.py
python src/lda.py
python src/tsne.py
python src/umap_reduction.py
python src/autoencoder.py
python src/ica.py
python src/feature_selection.py
```

## 9. Results

The project generates:

- Feature selection results.
- Reduced dimensional datasets.
- PCA visualization.
- LDA visualization.
- t-SNE visualization.
- UMAP visualization.
- Autoencoder visualization.
- ICA visualization.

Generated CSV files are stored in results/outputs/.

Generated plots are stored in results/plots/.

## 10. Conclusion

This project demonstrates how dimensionality reduction
simplifies high-dimensional datasets.

It explores feature selection and six feature extraction
algorithms and demonstrates their implementation using
Python.

Each algorithm has different advantages and is suitable
for different machine learning tasks.

---

## Author

**Esknder Mulugeta**

**Student ID: 0720/16**
