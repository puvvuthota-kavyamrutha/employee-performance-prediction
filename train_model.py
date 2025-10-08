import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb
from MultiColumnLabelEncoder import MultiColumnLabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Ensure static folder exists
os.makedirs("static", exist_ok=True)

# Load dataset
data = pd.read_csv('./content/garments_worker_productivity.csv')

# Drop unnecessary column
data.drop(['wip'], axis=1, inplace=True)

# Handle date column
data['date'] = pd.to_datetime(data['date'])
data['month'] = data['date'].dt.month
data.drop(['date'], axis=1, inplace=True)

# Fix department names
data['department'] = data['department'].apply(lambda x: 'finishing' if x.replace(" ", "") == 'finishing' else 'sewing')

# Encode categorical columns
Mcle = MultiColumnLabelEncoder()
data = Mcle.fit_transform(data)

# Split data
X = data.drop(['actual_productivity'], axis=1)
y = data['actual_productivity']

x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

# Train models
print("Training models...")

# Linear Regression
model_lr = LinearRegression()
model_lr.fit(x_train, y_train)
pred_lr = model_lr.predict(x_test)
print("Linear Regression R2:", r2_score(y_test, pred_lr))

# Random Forest
model_rf = RandomForestRegressor(n_estimators=200, max_depth=5)
model_rf.fit(x_train, y_train)
pred_rf = model_rf.predict(x_test)
print("Random Forest R2:", r2_score(y_test, pred_rf))

# XGBoost
model_xgb = xgb.XGBRegressor(n_estimators=200, max_depth=5, learning_rate=0.1)
model_xgb.fit(x_train, y_train)
pred_xgb = model_xgb.predict(x_test)
print("XGBoost R2:", r2_score(y_test, pred_xgb))

# Save models
with open('model_lr.pkl', 'wb') as f:
    pickle.dump(model_lr, f)
with open('model_rf.pkl', 'wb') as f:
    pickle.dump(model_rf, f)
with open('model_xgb.pkl', 'wb') as f:
    pickle.dump(model_xgb, f)

# Save correlation heatmap
numeric_data = data.select_dtypes(include=[float, int])
corrMatrix = numeric_data.corr()
plt.figure(figsize=(15, 15))
sns.heatmap(corrMatrix, annot=True, linewidths=0.5)
plt.title("Correlation Heatmap")
plt.savefig('static/correlation_matrix.png')
plt.close()

print("\n✅ Models trained and saved successfully!")
