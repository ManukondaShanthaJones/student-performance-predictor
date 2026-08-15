import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

print("STUDENT PERFORMANCE PREDICTOR")
print("=" * 30)
print("Predicts a student's final grade (G3)")
print("using academic, study and lifestyle factors.")

data = pd.read_csv("data/student_data.csv")

print("Dataset loaded successfully!")
print("Shape:", data.shape)

X = data[
    [
        "studytime",
        "failures",
        "absences",
        "health",
        "famsup",
        "internet",
        "goout",
        "G1",
        "G2"
    ]
]

y = data["G3"]

categorical_features = ["famsup", "internet"]

numerical_features = [
    "studytime",
    "failures",
    "absences",
    "health",
    "goout",
    "G1",
    "G2"
]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ],
    remainder="passthrough"
)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training students:", len(X_train))
print("Testing students:", len(X_test))

X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train_processed, y_train)

print("Model training completed!")

predictions = model.predict(X_test_processed)

mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("\nMODEL PERFORMANCE")
print("-------------------------")
print("Mean Absolute Error:", round(mae, 2))
print("Mean Squared Error:", round(mse, 2))
print("R2 Score:", round(r2, 2))

results = pd.DataFrame({
    "Actual G3": y_test.values,
    "Predicted G3": predictions.round(2)
})

print("\nSample Predictions:")
print(results.head(10))

feature_names = preprocessor.get_feature_names_out()

importance = model.feature_importances_

feature_importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nMOST IMPORTANT FEATURES")
print("-------------------------")
print(feature_importance)
