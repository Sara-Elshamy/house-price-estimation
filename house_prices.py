# Load Ames housing data or an uploaded Kaggle train.csv
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

if Path("train.csv").exists():
    homes = pd.read_csv("train.csv")
else:
    homes = fetch_openml(data_id=42165, as_frame=True).frame
features = ["GrLivArea", "YearBuilt", "OverallQual", "LotArea",
            "Neighborhood", "HouseStyle"]
X = homes[features].copy()
X[features[:4]] = X[features[:4]].apply(pd.to_numeric)
y = pd.to_numeric(homes["SalePrice"])
train, test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Compare forest settings using only training data
categories = make_pipeline(SimpleImputer(strategy="most_frequent"),
                           OneHotEncoder(handle_unknown="ignore"))
prepare = ColumnTransformer([
    ("numbers", SimpleImputer(strategy="median"), features[:4]),
    ("categories", categories, features[4:]),
])
forest = make_pipeline(
    prepare, RandomForestRegressor(n_estimators=100, random_state=42)
)
search = GridSearchCV(forest, {"randomforestregressor__min_samples_leaf": [1, 3]},
                      cv=5, scoring="neg_mean_absolute_error")
search.fit(train, y_train)
baseline = DummyRegressor(strategy="median").fit(train, y_train)

# Evaluate once and inspect the five largest absolute errors
print("Selected setting:", search.best_params_)
for name, estimator in [("Median", baseline), ("Forest", search)]:
    prediction = estimator.predict(test)
    print(f"{name} mean absolute error: ${mean_absolute_error(y_test, prediction):,.0f}")
review = test.copy()
review["actual"] = y_test
review["predicted"] = search.predict(test).round()
review["error"] = (review["actual"] - review["predicted"]).abs()
print(review.nlargest(5, "error").to_string(index=False))
