import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Dataset
data = {
    'Area': [500, 800, 1000, 1200, 1500, 1800, 2000],
    'Price': [15, 25, 30, 36, 45, 54, 60]
}

df = pd.DataFrame(data)

X = df[['Area']]
y = df['Price']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model training
model = LinearRegression()
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

print("R2 Score:", r2_score(y_test, y_pred))

# New prediction
new_area = [[1600]]
print("Predicted price for 1600 sq.ft:", model.predict(new_area)[0])