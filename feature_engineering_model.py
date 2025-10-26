
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# --- 1. Load and Prepare Data ---

try:
    df = pd.read_csv('Life Expectancy Data.csv')
except FileNotFoundError:
    print("Error: 'Life Expectancy Data.csv' not found.")
    exit()

# Clean column names
df.columns = df.columns.str.strip()

# Impute missing values
missing_cols = df.select_dtypes(include=np.number).columns.tolist()
for col in missing_cols:
    if df[col].isnull().any():
        df[col] = df.groupby('Country')[col].transform(lambda x: x.fillna(x.mean()))
        df[col].fillna(df[col].mean(), inplace=True)

# --- 2. Feature Engineering ---

print("--- Feature Engineering ---")

# a. Encoding Categorical Features
df['Status'] = df['Status'].apply(lambda x: 1 if x == 'Developed' else 0)
print("- Encoded 'Status' column to numerical (1 for Developed, 0 for Developing).")

# b. Creating Derived Features
df['Schooling_sq'] = df['Schooling']**2
df['Income_sq'] = df['Income composition of resources']**2
df['Schooling_x_Income'] = df['Schooling'] * df['Income composition of resources']
print("- Created polynomial features: 'Schooling_sq', 'Income_sq'.")
print("- Created interaction feature: 'Schooling_x_Income'.")

# --- 3. Feature Selection ---

# Base features + new derived features
features = [
    'Schooling', 
    'Income composition of resources', 
    'Adult Mortality',
    'BMI', 
    'HIV/AIDS',
    'Diphtheria',
    'Polio',
    'thinness  1-19 years',
    'Status',
    # Derived features
    'Schooling_sq',
    'Income_sq',
    'Schooling_x_Income'
]

target = 'Life expectancy'

X = df[features]
y = df[target]

# --- 4. Data Splitting and Scaling ---

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# --- 5. Modeling & Evaluation ---

model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

r2 = r2_score(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)

print("\n--- Model Evaluation with Feature Engineering ---")
print(f"- **R-squared (R²):** {r2:.4f}")
print(f"- **Mean Squared Error (MSE):** {mse:.4f}")
print(f"- **Mean Absolute Error (MAE):** {mae:.4f}")

# --- Comparison and Interpretation ---

# Previous R-squared was ~0.8079
print("\n**Comparison & Interpretation:**")
if r2 > 0.8079:
    print(f"- The new R-squared ({r2:.4f}) is an improvement over the previous model (~0.8079).")
    print("- This suggests that the new derived features (polynomial and interaction terms) successfully captured more of the complex relationships in the data, leading to a more accurate model.")
else:
    print(f"- The new R-squared ({r2:.4f}) is not a significant improvement over the previous model (~0.8079).")
    print("- This might indicate that the added features did not provide substantial new information or potentially introduced noise.")

# --- 6. Visualization ---

plt.figure(figsize=(10, 8))
sns.scatterplot(x=y_test, y=y_pred, alpha=0.6, label='Predictions')
sns.regplot(x=y_test, y=y_pred, scatter=False, color='red', line_kws={'linewidth': 2}, label='Regression Line (with 95% CI)')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--', lw=2, label='Ideal Prediction (y=x)')
plt.title('Actual vs. Predicted Life Expectancy (with Feature Engineering)', fontsize=14)
plt.xlabel('Actual Life Expectancy (Years)')
plt.ylabel('Predicted Life Expectancy (Years)')
plt.legend()
plt.grid(True)
plt.savefig('prediction_plot_feature_engineered.png')
plt.close()

print("\n- A new prediction plot has been saved as `prediction_plot_feature_engineered.png`.")
