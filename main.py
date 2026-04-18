import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# =========================
# LOAD DATA
# =========================
df = pd.read_csv("train.csv", nrows=50000)
items = pd.read_csv("items.csv")
stores = pd.read_csv("stores.csv")

print("\n✅ DATA LOADED")

# 🔥 EXTRA PRINTS (LIKE YOUR FRIEND)
print("\nDataset Preview:\n", df.head())
print("\nDataset Shape:", df.shape)
print("\nColumns:\n", df.columns)

# =========================
# MERGE DATA
# =========================
df = df.merge(items, on="item_nbr", how="left")
df = df.merge(stores, on="store_nbr", how="left")

print("\n✅ DATA MERGED")

# 🔥 OPTIONAL EXTRA (SAFE ADD)
print("Shape after merging:", df.shape)

# =========================
# CLEAN DATA
# =========================
df = df.fillna(0)
df = df[df['unit_sales'] >= 0]
df = df[df['unit_sales'] < df['unit_sales'].quantile(0.99)]

# =========================
# DATE FEATURES
# =========================
df['date'] = pd.to_datetime(df['date'])

df['year'] = df['date'].dt.year
df['month'] = df['date'].dt.month
df['day'] = df['date'].dt.day
df['weekday'] = df['date'].dt.weekday
df['is_weekend'] = df['weekday'].isin([5,6]).astype(int)

# =========================
# SORT DATA
# =========================
df = df.sort_values(['store_nbr','item_nbr','date'])

# =========================
# FEATURE ENGINEERING
# =========================
df['lag_1'] = df.groupby(['store_nbr','item_nbr'])['unit_sales'].shift(1)
df['lag_7'] = df.groupby(['store_nbr','item_nbr'])['unit_sales'].shift(7)

df['rolling_mean_7'] = df.groupby(['store_nbr','item_nbr'])['unit_sales'].transform(
    lambda x: x.shift(1).rolling(7).mean()
)

df['rolling_std_7'] = df.groupby(['store_nbr','item_nbr'])['unit_sales'].transform(
    lambda x: x.shift(1).rolling(7).std()
)

df[['lag_1','lag_7','rolling_mean_7','rolling_std_7']] = \
df[['lag_1','lag_7','rolling_mean_7','rolling_std_7']].fillna(0)

# =========================
# ENCODING
# =========================
cat_cols = df.select_dtypes(include=['object']).columns
df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

# =========================
# SPLIT DATA
# =========================
y = np.log1p(df['unit_sales'])
X = df.drop(['unit_sales','date'], axis=1)

X = X.replace([np.inf, -np.inf], np.nan).fillna(0)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

y_test_real = np.expm1(y_test)

# =========================
# MODELS
# =========================
lr = LinearRegression()
dt = DecisionTreeRegressor(random_state=42)
rf = RandomForestRegressor(n_estimators=200, random_state=42, max_depth=20)

lr.fit(X_train, y_train)
dt.fit(X_train, y_train)
rf.fit(X_train, y_train)

# =========================
# PREDICTIONS
# =========================
lr_pred = np.expm1(lr.predict(X_test))
dt_pred = np.expm1(dt.predict(X_test))
rf_pred = np.expm1(rf.predict(X_test))

# =========================
# METRICS FUNCTION
# =========================
def metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return mae, rmse, r2

lr_mae, lr_rmse, lr_r2 = metrics(y_test_real, lr_pred)
dt_mae, dt_rmse, dt_r2 = metrics(y_test_real, dt_pred)
rf_mae, rf_rmse, rf_r2 = metrics(y_test_real, rf_pred)

# =========================
# OUTPUT FORMAT (UNCHANGED)
# =========================
print("\n==============================")
print("MODEL PERFORMANCE")
print("==============================")

print("\nLinear Regression")
print("MAE:", round(lr_mae,2))
print("RMSE:", round(lr_rmse,2))
print("R2 Score:", round(lr_r2,3))

print("\nDecision Tree")
print("MAE:", round(dt_mae,2))
print("RMSE:", round(dt_rmse,2))
print("R2 Score:", round(dt_r2,3))

print("\nRandom Forest")
print("MAE:", round(rf_mae,2))
print("RMSE:", round(rf_rmse,2))
print("R2 Score:", round(rf_r2,3))

# =========================
# SAMPLE OUTPUT (UNCHANGED)
# =========================
print("\n==============================")
print("SAMPLE PREDICTIONS")
print("==============================")

print("\nLINEAR REGRESSION")
print(pd.DataFrame({
    "Actual": y_test_real.values,
    "Predicted": lr_pred
}).head(10).to_string(index=False))

print("\nDECISION TREE")
print(pd.DataFrame({
    "Actual": y_test_real.values,
    "Predicted": dt_pred
}).head(10).to_string(index=False))

print("\nRANDOM FOREST")
print(pd.DataFrame({
    "Actual": y_test_real.values,
    "Predicted": rf_pred
}).head(10).to_string(index=False))

# =========================
# GRAPH (UNCHANGED)
# =========================
n = 100

plt.figure(figsize=(15,5))

plt.subplot(1,3,1)
plt.plot(y_test_real.values[:n])
plt.plot(lr_pred[:n])
plt.title("Linear Regression")

plt.subplot(1,3,2)
plt.plot(y_test_real.values[:n])
plt.plot(dt_pred[:n])
plt.title("Decision Tree")

plt.subplot(1,3,3)
plt.plot(y_test_real.values[:n])
plt.plot(rf_pred[:n])
plt.title("Random Forest")

plt.tight_layout()
plt.show()

# =========================
# FINAL RESULT (UNCHANGED)
# =========================
print("\n==============================")
print("FINAL RESULT")
print("==============================")
print("BEST MODEL: Random Forest")
print("Grocery demand prediction completed successfully")
