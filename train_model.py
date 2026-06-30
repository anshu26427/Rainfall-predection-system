import pandas as pd
import pickle
from sklearn.utils import resample
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier

df = pd.read_csv("Rainfall.csv")

df.columns = df.columns.str.strip()

df.drop(columns=["day"], inplace=True)

df.dropna(inplace=True)

df["rainfall"] = df["rainfall"].map({"yes": 1, "no": 0})

df.drop(columns=["maxtemp", "temparature", "mintemp"], inplace=True)

df_minority = df[df["rainfall"] == 0]
df_majority = df[df["rainfall"] == 1]

df_majority_downsampled = resample(
    df_majority,
    replace=False,
    n_samples=len(df_minority),
    random_state=42
)

df_balanced = pd.concat([df_majority_downsampled, df_minority])

df_balanced = df_balanced.sample(frac=1, random_state=42)

X = df_balanced.drop("rainfall", axis=1)
y = df_balanced["rainfall"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

param_grid = {
    "n_estimators": [100, 200, 300],
    "max_depth": [None, 10, 20, 30],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "bootstrap": [True, False]
}

rf = RandomForestClassifier(random_state=42)

grid_search = GridSearchCV(
    rf,
    param_grid,
    cv=5,
    n_jobs=-1,
    verbose=2
)

grid_search.fit(X_train, y_train)

best_rf = grid_search.best_estimator_

model_data = {
    "model": best_rf,
    "feature_names": X.columns.tolist()
}

with open("rainfall_prediction_model.pkl", "wb") as f:
    pickle.dump(model_data, f)

print("Model saved successfully.")