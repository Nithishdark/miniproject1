
import numpy as np
import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Lasso
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ==================================================
# 1. LOAD AND CLEAN DATA
# ==================================================

df = pd.read_csv("data.csv")

# Convert date column to datetime
df["date"] = pd.to_datetime(df["date"], errors="coerce")

# Extract date features
df["Month"] = df["date"].dt.month
df["Day"] = df["date"].dt.day
df["DayOfWeek"] = df["date"].dt.day_of_week

# Remove invalid prices
df = df[df["price"] > 0].copy()

# Remove the two identified suspicious price records
outlier_mask = (
    ((df["price"] == 26590000) &
     (df["street"] == "12005 SE 219th Ct"))
    |
    ((df["price"] == 12899000) &
     (df["street"] == "5426 40th Ave W"))
)

df = df.loc[~outlier_mask].copy()

print("Dataset shape after cleaning:", df.shape)


# ==================================================
# 2. SEPARATE FEATURES AND TARGET
# ==================================================

X = df.drop(
    columns=[
        "price",
        "date",
        "country",
        "street",
        "Year",
        "sqft_living"
    ],
    errors="ignore"
)

y = df["price"]


# ==================================================
# 3. IDENTIFY NUMERICAL AND CATEGORICAL FEATURES
# ==================================================

categorical_features = ["city", "statezip"]

numeric_features = X.select_dtypes(
    include=np.number
).columns.tolist()


# ==================================================
# 4. PREPROCESSING
# ==================================================

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categories",
            OneHotEncoder(
                handle_unknown="ignore",
                drop="first"
            ),
            categorical_features
        ),
        (
            "numerical",
            StandardScaler(),
            numeric_features
        )
    ],
    remainder="drop"
)


# ==================================================
# 5. TRAIN-TEST SPLIT
# ==================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42
)


# ==================================================
# 6. CREATE LASSO PIPELINE
# ==================================================

lasso_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", Lasso(
        max_iter=200000,
        tol=1e-4
    ))
])


# ==================================================
# 7. HYPERPARAMETER TUNING
# ==================================================

lasso_param_grid = {
    "regressor__alpha": np.logspace(1, 3, 21)
}

lasso_search = GridSearchCV(
    estimator=lasso_pipeline,
    param_grid=lasso_param_grid,
    cv=5,
    scoring="neg_mean_absolute_error",
    n_jobs=-1
)

lasso_search.fit(X_train, y_train)


# ==================================================
# 8. GET BEST MODEL AND MAKE PREDICTIONS
# ==================================================

best_lasso = lasso_search.best_estimator_

train_predictions = best_lasso.predict(X_train)
test_predictions = best_lasso.predict(X_test)


# ==================================================
# 9. EVALUATE MODEL
# ==================================================

print("\n========== LASSO REGRESSION ==========")

print("Best alpha:", lasso_search.best_params_)

print("Cross-validation MAE:", -lasso_search.best_score_)

print(
    "Training MAE:",
    mean_absolute_error(y_train, train_predictions)
)

print(
    "Testing MAE:",
    mean_absolute_error(y_test, test_predictions)
)

print(
    "Training R2:",
    r2_score(y_train, train_predictions)
)

print(
    "Testing R2:",
    r2_score(y_test, test_predictions)
)


# ==================================================
# 10. CHECK CONVERGENCE
# ==================================================

lasso_model = best_lasso.named_steps["regressor"]

print("\n========== CONVERGENCE ==========")
print("Iterations used:", lasso_model.n_iter_)
print("Duality gap:", lasso_model.dual_gap_)


# ==================================================
# 11. SAVE FINAL MODEL PIPELINE
# ==================================================

joblib.dump(best_lasso, "lasso_pipeline.joblib")

print("\nModel pipeline saved successfully!")
