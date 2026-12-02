
# Predicting Used Car Prices Using Machine Learning
# Author: Zach Sanders

from pathlib import Path
from time import perf_counter

import kagglehub
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from sklearn.inspection import permutation_importance


# --------------------------------------------------
# 1. PROJECT SETUP
# --------------------------------------------------

RANDOM_STATE = 42

RESULTS = Path("results")
RESULTS.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid")

print("USED CAR PRICE PREDICTION")
print("=" * 50)


def save_plot(filename):
    plt.tight_layout()
    plt.savefig(
        RESULTS / filename,
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()


# --------------------------------------------------
# 2. DOWNLOAD AND LOAD DATASET
# --------------------------------------------------

print("\nDownloading dataset...")

dataset_path = Path(
    kagglehub.dataset_download(
        "adityadesai13/used-car-dataset-ford-and-mercedes"
    )
)

manufacturers = {
    "audi.csv": "Audi",
    "bmw.csv": "BMW",
    "ford.csv": "Ford",
    "hyundi.csv": "Hyundai",
    "merc.csv": "Mercedes-Benz",
    "skoda.csv": "Skoda",
    "toyota.csv": "Toyota",
    "vauxhall.csv": "Vauxhall",
    "vw.csv": "Volkswagen"
}

numeric_features = [
    "year",
    "mileage",
    "tax",
    "mpg",
    "engineSize"
]

categorical_features = [
    "brand",
    "model",
    "transmission",
    "fuelType"
]

features = numeric_features + categorical_features

dataframes = []

for filename, brand in manufacturers.items():

    matches = list(dataset_path.rglob(filename))

    if not matches:
        raise FileNotFoundError(filename)

    temporary_df = pd.read_csv(matches[0])

    temporary_df.columns = temporary_df.columns.str.strip()

    temporary_df = temporary_df.rename(
        columns={"tax(£)": "tax"}
    )

    temporary_df["brand"] = brand

    temporary_df = temporary_df[
        features + ["price"]
    ]

    dataframes.append(temporary_df)

    print(f"{brand}: {len(temporary_df):,} records")

df = pd.concat(dataframes, ignore_index=True)

original_size = len(df)

print("\nOriginal dataset size:", original_size)
print("Number of predictive features:", len(features))

print("\nFirst five records:")
print(df.head())

print("\nDataset information:")
df.info()

print("\nMissing values:")
print(df.isnull().sum())


# --------------------------------------------------
# 3. DATA CLEANING AND PREPROCESSING
# --------------------------------------------------

for column in numeric_features + ["price"]:
    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )

for column in categorical_features:
    df[column] = df[column].apply(
        lambda value: value.strip()
        if isinstance(value, str)
        else np.nan
    )

df = df.replace([np.inf, -np.inf], np.nan)

# Remove records without a valid target.
df = df.dropna(subset=["price"])

# Remove identical records.
df = df.drop_duplicates()

# Exclude invalid prices and mileage values.
df = df[
    (df["price"] > 0) &
    ((df["mileage"] >= 0) | df["mileage"].isna())
]

# Correct impossible feature values.
df.loc[
    ~df["year"].between(1900, 2020),
    "year"
] = np.nan

for column in ["tax", "mpg", "engineSize"]:
    df.loc[df[column] < 0, column] = np.nan

df = df.reset_index(drop=True)

print("\nCleaned dataset size:", len(df))
print("Removed records:", original_size - len(df))

assert len(df) >= 10000
assert len(features) >= 5

print("\nDescriptive statistics:")
print(df.describe())

df.describe(include="all").to_csv(
    RESULTS / "dataset_statistics.csv"
)

df.isnull().sum().to_csv(
    RESULTS / "missing_values.csv",
    header=["missing_count"]
)


# --------------------------------------------------
# 4. EXPLORATORY DATA ANALYSIS
# --------------------------------------------------

# Figure 1: Price distribution

plt.figure(figsize=(10, 6))

sns.histplot(
    df["price"],
    bins=60,
    kde=True
)

plt.title("Distribution of Used Car Prices")
plt.xlabel("Price (GBP)")
plt.ylabel("Number of Vehicles")

save_plot("price_distribution.png")


# Figure 2: Correlation matrix

plt.figure(figsize=(9, 7))

correlation = df[
    numeric_features + ["price"]
].corr()

sns.heatmap(
    correlation,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0
)

plt.title("Correlation Between Numerical Features")

save_plot("correlation_matrix.png")


# Figure 3: Mileage versus price

sample = df.sample(
    n=min(10000, len(df)),
    random_state=RANDOM_STATE
)

plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=sample,
    x="mileage",
    y="price",
    alpha=0.25
)

plt.title("Vehicle Mileage vs. Price")
plt.xlabel("Mileage (Miles)")
plt.ylabel("Price (GBP)")

save_plot("mileage_vs_price.png")


# Figure 4: Prices by manufacturer

plt.figure(figsize=(12, 7))

sns.boxplot(
    data=df,
    x="brand",
    y="price",
    showfliers=False
)

plt.title("Vehicle Price by Manufacturer")
plt.xlabel("Manufacturer")
plt.ylabel("Price (GBP)")
plt.xticks(rotation=35)

save_plot("price_by_brand.png")


# Figure 5: Average price by model year

average_price = df.groupby("year")["price"].mean()

plt.figure(figsize=(10, 6))

plt.plot(
    average_price.index,
    average_price.values,
    marker="o"
)

plt.title("Average Vehicle Price by Model Year")
plt.xlabel("Model Year")
plt.ylabel("Average Price (GBP)")

save_plot("price_by_year.png")


# --------------------------------------------------
# 5. TRAINING, VALIDATION AND TESTING SPLIT
# --------------------------------------------------

X = df[features]
y = df["price"]

# Reserve 20% for final testing.

X_train_val, X_test, y_train_val, y_test = (
    train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE
    )
)

# Split remaining data into training and validation.
# Overall proportions: 70%, 10%, 20%.

X_train, X_val, y_train, y_val = (
    train_test_split(
        X_train_val,
        y_train_val,
        test_size=0.125,
        random_state=RANDOM_STATE
    )
)

print("\nDataset split:")
print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Testing samples:", len(X_test))


# --------------------------------------------------
# 6. PREPROCESSING PIPELINE
# --------------------------------------------------

def create_preprocessor():

    numerical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler()
        )
    ])

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(handle_unknown="ignore")
        )
    ])

    return ColumnTransformer([
        (
            "numerical",
            numerical_pipeline,
            numeric_features
        ),
        (
            "categorical",
            categorical_pipeline,
            categorical_features
        )
    ])


# --------------------------------------------------
# 7. MACHINE LEARNING MODELS
# --------------------------------------------------

models = {

    "Linear Regression": LinearRegression(),

    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        max_depth=18,
        min_samples_leaf=3,
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),

    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=200,
        learning_rate=0.1,
        max_depth=4,
        random_state=RANDOM_STATE
    )
}


def evaluate(actual, predicted):

    return {
        "MAE": mean_absolute_error(
            actual, predicted
        ),

        "RMSE": np.sqrt(
            mean_squared_error(actual, predicted)
        ),

        "R2": r2_score(
            actual, predicted
        )
    }


trained_models = {}
results = []


# --------------------------------------------------
# 8. TRAIN AND VALIDATE MODELS
# --------------------------------------------------

for name, model in models.items():

    print(f"\nTraining {name}...")

    pipeline = Pipeline([
        ("preprocessor", create_preprocessor()),
        ("model", model)
    ])

    start_time = perf_counter()

    pipeline.fit(X_train, y_train)

    training_time = perf_counter() - start_time

    train_predictions = pipeline.predict(X_train)

    val_predictions = pipeline.predict(X_val)

    train_metrics = evaluate(
        y_train,
        train_predictions
    )

    val_metrics = evaluate(
        y_val,
        val_predictions
    )

    trained_models[name] = pipeline

    results.append({
        "Model": name,
        "Training_R2": train_metrics["R2"],
        "Validation_MAE": val_metrics["MAE"],
        "Validation_RMSE": val_metrics["RMSE"],
        "Validation_R2": val_metrics["R2"],
        "Training_Time_Seconds": training_time
    })

    print("Validation MAE:", round(
        val_metrics["MAE"], 2
    ))

    print("Validation RMSE:", round(
        val_metrics["RMSE"], 2
    ))

    print("Validation R2:", round(
        val_metrics["R2"], 4
    ))


# Select the best model using validation RMSE.

results_df = pd.DataFrame(results)

best_index = results_df["Validation_RMSE"].idxmin()

best_name = results_df.loc[
    best_index, "Model"
]

best_model = trained_models[best_name]

print("\nBest model based on validation:", best_name)


# --------------------------------------------------
# 9. FINAL TESTING
# --------------------------------------------------

test_predictions = {}

for name, pipeline in trained_models.items():

    predictions = pipeline.predict(X_test)

    test_predictions[name] = predictions

    metrics = evaluate(y_test, predictions)

    index = results_df.index[
        results_df["Model"] == name
    ][0]

    results_df.loc[index, "Test_MAE"] = metrics["MAE"]

    results_df.loc[index, "Test_RMSE"] = metrics["RMSE"]

    results_df.loc[index, "Test_R2"] = metrics["R2"]


results_df.to_csv(
    RESULTS / "metrics.csv",
    index=False
)

print("\nFINAL MODEL RESULTS")
print(results_df.round(4).to_string(index=False))


# --------------------------------------------------
# 10. MODEL COMPARISON
# --------------------------------------------------

plt.figure(figsize=(10, 6))

sns.barplot(
    data=results_df,
    x="Model",
    y="Test_RMSE",
    color="steelblue"
)

plt.title("Model Performance Comparison")
plt.xlabel("Machine Learning Model")
plt.ylabel("Test RMSE (GBP)")

save_plot("model_comparison.png")


# --------------------------------------------------
# 11. ACTUAL VS. PREDICTED PRICES
# --------------------------------------------------

best_predictions = test_predictions[best_name]

plt.figure(figsize=(8, 8))

plt.scatter(
    y_test,
    best_predictions,
    alpha=0.2,
    s=12
)

minimum = min(
    y_test.min(),
    best_predictions.min()
)

maximum = max(
    y_test.max(),
    best_predictions.max()
)

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    "r--",
    label="Perfect Prediction"
)

plt.title(f"Actual vs. Predicted Prices: {best_name}")
plt.xlabel("Actual Price (GBP)")
plt.ylabel("Predicted Price (GBP)")
plt.legend()

save_plot("actual_vs_predicted.png")


# --------------------------------------------------
# 12. RESIDUAL ANALYSIS
# --------------------------------------------------

residuals = y_test.to_numpy() - best_predictions

plt.figure(figsize=(10, 6))

plt.scatter(
    best_predictions,
    residuals,
    alpha=0.2,
    s=12
)

plt.axhline(
    y=0,
    color="red",
    linestyle="--"
)

plt.title(f"Residual Analysis: {best_name}")
plt.xlabel("Predicted Price (GBP)")
plt.ylabel("Actual Minus Predicted Price (GBP)")

save_plot("residuals.png")


# --------------------------------------------------
# 13. FEATURE IMPORTANCE
# --------------------------------------------------

importance_sample = X_test.sample(
    n=min(3000, len(X_test)),
    random_state=RANDOM_STATE
)

importance_targets = y_test.loc[
    importance_sample.index
]

importance = permutation_importance(
    best_model,
    importance_sample,
    importance_targets,
    scoring="neg_mean_absolute_error",
    n_repeats=5,
    random_state=RANDOM_STATE,
    n_jobs=1
)

importance_df = pd.DataFrame({

    "Feature": features,

    "Importance": importance.importances_mean,

    "Standard_Deviation": importance.importances_std

}).sort_values(
    "Importance",
    ascending=False
)

importance_df.to_csv(
    RESULTS / "feature_importance.csv",
    index=False
)

plt.figure(figsize=(10, 6))

sns.barplot(
    data=importance_df,
    x="Importance",
    y="Feature",
    color="steelblue"
)

plt.title(f"Feature Importance: {best_name}")
plt.xlabel("Increase in MAE After Feature Shuffling")
plt.ylabel("Vehicle Feature")

save_plot("feature_importance.png")


# --------------------------------------------------
# 14. EXAMPLE VEHICLE PREDICTION
# --------------------------------------------------

example_car = pd.DataFrame([{

    "year": 2017,

    "mileage": 47000,

    "tax": 150,

    "mpg": 45.0,

    "engineSize": 2.0,

    "brand": "Audi",

    "model": "A3",

    "transmission": "Automatic",

    "fuelType": "Petrol"

}])

example_prediction = best_model.predict(
    example_car
)[0]

print("\nExample vehicle:")
print(example_car.to_string(index=False))

print(
    f"Predicted listing price: GBP {example_prediction:,.2f}"
)


# --------------------------------------------------
# 15. EXPORT RESULTS
# --------------------------------------------------

prediction_df = X_test.copy()

prediction_df["Actual_Price"] = y_test

for name, predictions in test_predictions.items():

    column_name = name.replace(" ", "_")

    prediction_df[column_name] = predictions

prediction_df.to_csv(
    RESULTS / "predictions.csv",
    index=False
)

summary = f"""
USED CAR PRICE PREDICTION

Original samples: {original_size}
Cleaned samples: {len(df)}
Removed samples: {original_size - len(df)}
Predictive features: {len(features)}

Training samples: {len(X_train)}
Validation samples: {len(X_val)}
Testing samples: {len(X_test)}

Best validation model: {best_name}

MODEL RESULTS

{results_df.round(4).to_string(index=False)}

FEATURE IMPORTANCE

{importance_df.round(4).to_string(index=False)}

EXAMPLE VEHICLE

{example_car.to_string(index=False)}

Predicted listing price: GBP {example_prediction:,.2f}
"""

(RESULTS / "summary.txt").write_text(
    summary,
    encoding="utf-8"
)

print("\nProject execution complete.")
print("All results saved in the results folder.")
