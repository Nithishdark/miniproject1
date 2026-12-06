import numpy as np
import pandas as pd
from pandas import DataFrame
from pandas.core.common import random_state
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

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
y=df["price"]

#we need to convert text to numerical using oneHotEncoding

preprocessor = ColumnTransformer(
    transformers=[
        (
            "street",
            OneHotEncoder(
                handle_unknown="infrequent_if_exist",
                min_frequency=10,
            ),
            ["street"]
        ),
        (
            "other_categories",
            OneHotEncoder(
                handle_unknown="ignore",
                drop="first"
            ),
            ["city", "statezip"]
        )
    ],
    remainder="passthrough"
)

#training the model
xtrain,xtest,ytrain,ytest=train_test_split(
    x,y,
    test_size=0.25,
    random_state=42
)
model = Pipeline([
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
