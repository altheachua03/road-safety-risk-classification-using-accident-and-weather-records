
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def main():

    # 1. Load Dataset
    file_path = "road_safety_4000.csv"
    df = pd.read_csv(file_path)

    print("=== 1. DATASET LOADING & INSPECTION ===")
    print("Dataset shape (rows, columns):", df.shape)
    print("\nColumn data types:\n", df.dtypes.to_string())
    print("\nFirst 5 records:\n", df.head(5).to_string())

    print(
        "\nSummary statistics:\n",
        df.describe(include="all")
        .transpose()[["count", "mean", "std", "min", "50%", "max"]]
        .to_string(),
    )

    # 2. Data Quality Checks
    print("\n=== 2. DATA QUALITY CHECKS ===")

    # 2a. Missing Data
    print("\n[Missing Data]")
    print(df.isnull().sum().to_string())

    # 2b. Redundancy Check
    print("\n[Redundancy Check]")
    print(
        f"Unique Record_IDs: {df['Record_ID'].nunique()} / "
        f"{len(df)} (identifier-only column, dropped)"
    )

    print("Accident_Occurred vs Accident_Severity:")
    print(
        pd.crosstab(
            df["Accident_Occurred"],
            df["Accident_Severity"] == "No Accident"
        ).to_string()
    )

    print(
        "-> Accident_Severity is redundant/leaky for binary "
        "Accident_Occurred prediction and is excluded from features."
    )

    # 2c. Noise Data Check
    print("\n[Noise Data Check]")
    print("Raw Weather categories before cleaning:")
    print(df["Weather"].value_counts().to_string())

    # 2d. Duplicate Data Check
    print("\n[Duplicate Data Check]")
    print("Exact duplicate rows:", int(df.duplicated().sum()))
    print("Duplicate Record_IDs:", int(df["Record_ID"].duplicated().sum()))

    # 2e. Outlier Detection using IQR
    print("\n[Outlier Detection - IQR Method]")

    for col in ["Visibility_m", "Speed_Limit_kmh"]:

        s = df[col].dropna()

        q1 = s.quantile(0.25)
        q3 = s.quantile(0.75)
        iqr = q3 - q1

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        outlier_count = int(
            ((s < lower) | (s > upper)).sum()
        )

        print(
            f"{col}: Q1={q1:.2f}, Q3={q3:.2f}, IQR={iqr:.2f}, "
            f"Bounds=[{lower:.2f}, {upper:.2f}], "
            f"Outliers={outlier_count}"
        )

    # 3. Data Cleaning & Transformation
    df_clean = df.copy()

    df_clean["Weather"] = (
        df_clean["Weather"].astype(str).str.strip().str.title()
    )

    # Impute missing Visibility_m using weather-specific median
    df_clean["Visibility_m"] = df_clean.groupby("Weather")[
        "Visibility_m"
    ].transform(lambda s: s.fillna(s.median()))

    df_clean["Visibility_m"] = df_clean["Visibility_m"].fillna(
        df["Visibility_m"].median()
    )

    print("\n=== 3. PREPROCESSING OUTPUT (CLEANED DATA) ===")

    print(
        "Cleaned Weather categories:\n",
        df_clean["Weather"].value_counts().to_string()
    )

    print(
        "Total missing values after imputation:",
        int(df_clean.isnull().sum().sum())
    )

    # 4. Categorical Encoding & Feature Scaling
    feature_cols = [
        "Month",
        "Area_Type",
        "Road_Type",
        "Speed_Limit_kmh",
        "Weather",
        "Visibility_m",
        "Vehicle_Type",
    ]

    target_col = "Accident_Occurred"

    categorical_cols = [
        "Area_Type",
        "Road_Type",
        "Weather",
        "Vehicle_Type"
    ]

    numeric_cols = [
        "Month",
        "Speed_Limit_kmh",
        "Visibility_m"
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_cols,
            ),
            (
                "num",
                StandardScaler(),
                numeric_cols
            ),
        ]
    )

    X = df_clean[feature_cols]
    y = df_clean[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Show transformed feature dimensions
    X_train_transformed = preprocessor.fit_transform(X_train)

    print("\n=== 4. ENCODING & SCALING OUTPUT ===")
    print("One-Hot Encoded Categorical Columns:", categorical_cols)
    print("Standard-Scaled Numerical Columns:", numeric_cols)

    print(
        "Transformed training matrix shape:",
        X_train_transformed.shape
    )

    # 5. Model Development & Evaluation
    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=100,
                    max_depth=8,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    # Feature Importance
    ohe_feature_names = (
        model.named_steps["preprocessor"]
        .named_transformers_["cat"]
        .get_feature_names_out(categorical_cols)
    )

    all_feature_names = list(ohe_feature_names) + numeric_cols

    importances = (
        model.named_steps["classifier"].feature_importances_
    )

    feat_importance_df = pd.DataFrame(
        {
            "Feature": all_feature_names,
            "Importance": importances
        }
    ).sort_values("Importance", ascending=False)

    # Evaluation Metrics
    acc = accuracy_score(y_test, y_pred)

    prec_macro = precision_score(
        y_test, y_pred, average="macro", zero_division=0
    )

    rec_macro = recall_score(
        y_test, y_pred, average="macro", zero_division=0
    )

    f1_macro = f1_score(
        y_test, y_pred, average="macro", zero_division=0
    )

    cm = confusion_matrix(y_test, y_pred)

    print("\n=== 5. MODEL DEVELOPMENT & EVALUATION ===")
    print(f"Train samples: {len(X_train)} | Test samples: {len(X_test)}")
    print(f"Accuracy: {acc:.4f}")
    print(f"Macro Precision: {prec_macro:.4f}")
    print(f"Macro Recall: {rec_macro:.4f}")
    print(f"Macro F1-Score: {f1_macro:.4f}")

    print("\nConfusion Matrix:\n", cm)

    print(
        "\nClassification Report:\n",
        classification_report(
            y_test, y_pred, zero_division=0
        ),
    )

    print("Top 8 Most Important Features:")
    print(feat_importance_df.head(8).to_string(index=False))

    # 6. Graph Results
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Graph 1: Accident Rate by Road Type
    road_rates = (
        df_clean.groupby("Road_Type")["Accident_Occurred"]
        .mean() * 100
    ).sort_values(ascending=True)

    axes[0].barh(
        road_rates.index,
        road_rates.values,
        color="#2563eb"
    )

    axes[0].set_title("Accident Rate (%) by Road Type")
    axes[0].set_xlabel("Accident Rate (%)")

    for i, v in enumerate(road_rates.values):
        axes[0].text(
            v + 0.15, i, f"{v:.2f}%",
            va="center", fontsize=9
        )

    # Graph 2: Feature Importance
    top8 = feat_importance_df.head(8).iloc[::-1]

    axes[1].barh(
        top8["Feature"],
        top8["Importance"],
        color="#0d9488"
    )

    axes[1].set_title("Top 8 Feature Importances (Random Forest)")
    axes[1].set_xlabel("Importance Score")

    for i, v in enumerate(top8["Importance"].values):
        axes[1].text(
            v + 0.004, i, f"{v:.3f}",
            va="center", fontsize=9
        )

    plt.tight_layout()

    plt.savefig("road_safety_results.png", dpi=150)
    plt.close()

    print("\nSaved graph result: road_safety_results.png")


if __name__ == "__main__":
    main()
