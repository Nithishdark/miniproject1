import numpy as np
import pandas as pd
from pandas import DataFrame
from pandas.core.common import random_state
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

#imported data and seperated for x and y
df=pd.read_csv("data.csv")
df["date"] = pd.to_datetime(df["date"], errors="coerce")
df["Year"] = df["date"].dt.year
df["Month"] = df["date"].dt.month
df["Day"] = df["date"].dt.day
df["DayOfWeek"] = df["date"].dt.day_of_week
df = df[df["price"] > 0].copy()
df = df.drop(index=[4350, 4346]).reset_index(drop=True)
x=df.iloc[:,2:]
x= df.drop(
    columns=["price", "date", "country"],
    errors="ignore"
)
x= df.drop(
    columns=[
        "price",
        "date",
        "country",
        "street",
        "Year"
    ],
    errors="ignore"
)

y = df["price"]


#we need to convert text to numerical using oneHotEncoding

# Identify numerical columns
numeric_features = x.select_dtypes(
    include=np.number
).columns.tolist()

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categories",
            OneHotEncoder(
                handle_unknown="ignore",
                drop="first"
            ),
            ["city", "statezip"]
        ),
        (
            "numerical",
            StandardScaler(),
            numeric_features
        )
    ],
    remainder="drop"
)
#training the model
xtrain,xtest,ytrain,ytest=train_test_split(
    x,y,
    test_size=0.25,
    random_state=42
)
'''model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", LinearRegression())
])
#xtrain_encoded=preprocessor.fit_transform(xtrain)
#xtest_encoded=preprocessor.transform(xtest)

model.fit(xtrain,ytrain)
ypred = model.predict(xtest)

# Predictions on training data
train_pred = model.predict(xtrain)

# Training performance
print("Training MAE:",
      mean_absolute_error(ytrain, train_pred))

print("Training R2:",
      r2_score(ytrain, train_pred))

# Testing performance
print("Testing MAE:",
      mean_absolute_error(ytest, ypred))

print("Testing R2:",
      r2_score(ytest, ypred))

'''
lasso_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", Lasso(max_iter=50000))
])
lasso_param_grid = {
    "regressor__alpha": [
        1, 10, 100, 1000, 10000, 100000
    ]
}

lasso_search = GridSearchCV(
    estimator=lasso_pipeline,
    param_grid=lasso_param_grid,
    cv=5,
    scoring="neg_mean_absolute_error",
    n_jobs=-1
)

lasso_search.fit(xtrain, ytrain)

best_lasso = lasso_search.best_estimator_

lasso_pred = best_lasso.predict(xtest)

lasso_train_pred = best_lasso.predict(xtrain)

print("\n--- LASSO REGRESSION ---")

print("Best alpha:", lasso_search.best_params_)

print("CV MAE:", -lasso_search.best_score_)

print(
    "Training MAE:",
    mean_absolute_error(ytrain, lasso_train_pred)
)

print(
    "Testing MAE:",
    mean_absolute_error(ytest, lasso_pred)
)

print(
    "Training R2:",
    r2_score(ytrain, lasso_train_pred)
)

print(
    "Testing R2:",
    r2_score(ytest, lasso_pred)
)
import pickle

with open("lasso_model.pkl", "wb") as file:
    pickle.dump(lasso_search, file)
