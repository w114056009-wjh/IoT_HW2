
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

# Impute missing values (using the same strategy as before)
missing_cols = df.select_dtypes(include=np.number).columns.tolist()
for col in missing_cols:
    if df[col].isnull().any():
        df[col] = df.groupby('Country')[col].transform(lambda x: x.fillna(x.mean()))
        df[col].fillna(df[col].mean(), inplace=True)

# --- 2. Feature Engineering & Selection ---

# Convert 'Status' to numerical
df['Status'] = df['Status'].apply(lambda x: 1 if x == 'Developed' else 0)

# Select features based on EDA
features = [
    'Schooling', 
    'Income composition of resources',
    'Adult Mortality',
    'BMI',
    'HIV/AIDS',
    'Diphtheria',
    'Polio',
    'thinness  1-19 years',
    'Status'
]

target = 'Life expectancy'

X = df[features]
y = df[target]

# --- 3. Data Splitting and Scaling ---

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale numerical features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# --- 4. Modeling ---

# Create and train the Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# --- 5. Evaluation ---

# Make predictions on the test set
y_pred = model.predict(X_test)

# Calculate evaluation metrics
r2 = r2_score(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)

print("--- CRISP-DM: Modeling & Evaluation ---")
print("\n**4. Modeling:**")
print("- A Multiple Linear Regression model was trained using the selected features.")

print("\n**5. Evaluation:**")
print(f"- **R-squared (R²):** {r2:.4f}")
print(f"- **Mean Squared Error (MSE):** {mse:.4f}")
print(f"- **Mean Absolute Error (MAE):** {mae:.4f}")
print("\n**Interpretation:**")
print(f"- The R-squared value of {r2:.4f} indicates that approximately {r2*100:.2f}% of the variance in life expectancy can be explained by the selected features in our model. This suggests a strong fit.")
print(f"- The MAE of {mae:.4f} means that, on average, our model's predictions are about {mae:.2f} years away from the actual life expectancy.")


# --- 6. Visualization ---

plt.figure(figsize=(10, 8))

# Scatter plot of actual vs. predicted values
sns.scatterplot(x=y_test, y=y_pred, alpha=0.6, label='Predictions')

# Regression line with confidence interval
sns.regplot(x=y_test, y=y_pred, scatter=False, color='red', line_kws={'linewidth': 2}, label='Regression Line (with 95% CI)')

# Ideal prediction line (y=x)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--', lw=2, label='Ideal Prediction (y=x)')

plt.title('Actual vs. Predicted Life Expectancy', fontsize=16)
plt.xlabel('Actual Life Expectancy (Years)', fontsize=12)
plt.ylabel('Predicted Life Expectancy (Years)', fontsize=12)
plt.legend()
plt.grid(True)
plt.savefig('prediction_plot.png')
plt.close()

print("\n**6. Deployment (Conceptual):**")
print("- **Prediction Plot:** A plot showing actual vs. predicted values has been saved as `prediction_plot.png`.")
print("- **Model Deployment:** The trained model could be saved (e.g., using pickle or joblib) and deployed as a web service or integrated into a dashboard. This would allow stakeholders to input a country's health and economic indicators and receive a predicted life expectancy in real-time, helping to simulate the potential impact of policy changes.")
