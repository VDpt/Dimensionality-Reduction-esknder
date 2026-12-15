
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif, RFE
from sklearn.linear_model import LogisticRegression
from common import load_data, OUTPUTS

def run():
    X, y = load_data()

    # Filter method: SelectKBest
    selector = SelectKBest(score_func=f_classif, k=2)
    selector.fit(X, y)

    results = pd.DataFrame({
        "Feature": X.columns,
        "Score": selector.scores_,
        "Selected": selector.get_support()
    })

    results.to_csv(
        OUTPUTS / "feature_selection.csv",
        index=False
    )

    print("\nSelectKBest Results:")
    print(results)

    # Wrapper method: Recursive Feature Elimination
    model = LogisticRegression(max_iter=2000)
    rfe = RFE(model, n_features_to_select=2)
    rfe.fit(X, y)

    print("\nRFE Selected Features:")
    print(X.columns[rfe.support_].tolist())

    # Correlation analysis
    correlation = X.corr()
    correlation.to_csv(OUTPUTS / "correlation.csv")

if __name__ == "__main__":
    run()
