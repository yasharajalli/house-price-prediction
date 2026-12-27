import pandas as pd
from sklearn.datasets import fetch_california_housing
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import root_mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score
import joblib

data = fetch_california_housing(as_frame=True)
df = data.frame


print(df.head())
print(df.shape)
df.info()
print(df.describe())
print((df["MedHouseVal"] >= 5).sum())

plt.hist(df["MedHouseVal"], bins=50)
plt.xlabel("Median house value ($100,000)")
plt.ylabel("Number of neighborhoods")
plt.title("Distribution of house prices")
plt.show()


corr = df.corr()
print(corr["MedHouseVal"].sort_values(ascending=False))
plt.scatter(df["MedInc"], df["MedHouseVal"], alpha=0.2)
plt.xlabel("Median income ($10,000)")
plt.ylabel("Median house value ($100,000)")
plt.title("Income vs house price")
plt.show()


X = df.drop(["MedHouseVal"], axis=1)
y = df["MedHouseVal"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(X_train.shape, X_test.shape)
print(X.shape)
print(y.shape)

model = LinearRegression()
model.fit(X_train, y_train)
predictions = model.predict(X_test)
print(predictions[:5])
print(y_test.head().values)


rmse = root_mean_squared_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("RMSE:", rmse)
print("R2:", r2)

rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
rf_predictions = rf.predict(X_test)
rf_rmse = root_mean_squared_error(y_test, rf_predictions)
rf_r2 = r2_score(y_test, rf_predictions)

print("Random Forest RMSE:", rf_rmse)
print("Random Forest R2:", rf_r2)

importances = pd.Series(rf.feature_importances_, index=X.columns)
print(importances.sort_values(ascending=False))

importances.sort_values().plot(kind="barh")
plt.title("Feature importance (Random Forest)")
plt.xlabel("Importance")
plt.tight_layout()
plt.show()

scores = cross_val_score(rf, X, y, cv=5, scoring="neg_root_mean_squared_error", n_jobs=-1)
rmse_scores = -scores
print("RMSE per fold:", rmse_scores)
print("Mean RMSE:", rmse_scores.mean())
print("Std:", rmse_scores.std())

new_house = pd.DataFrame([{
    "MedInc": 8.3,
    "HouseAge": 41,
    "AveRooms": 6.9,
    "AveBedrms": 1.0,
    "Population": 322,
    "AveOccup": 2.5,
    "Latitude": 37.88,
    "Longitude": -122.23,
}])

price = rf.predict(new_house)
print("Predicted price: $", round(price[0] * 100000))
joblib.dump(rf, "model.joblib")
"""
model = joblib.load("model.joblib")
print(model.predict(new_house))
"""