import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
import joblib

# Load dataset
df = pd.read_csv('archive/seattle-weather.csv')

# Feature engineering: extract month from date for seasonality
if 'date' in df.columns:
    df['date'] = pd.to_datetime(df['date'])
    df['month'] = df['date'].dt.month

# Select features and target
X = df[['temp_max', 'temp_min', 'precipitation', 'wind', 'month']]
y = df['weather']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
clf = RandomForestClassifier(random_state=42)
clf.fit(X_train, y_train)

# Evaluate
y_pred = clf.predict(X_test)
print(classification_report(y_test, y_pred))

# Save model
joblib.dump(clf, 'weather_condition_predictor.joblib')

# Example prediction
def predict_weather(temp_max, temp_min, precipitation, wind, month):
    return clf.predict([[temp_max, temp_min, precipitation, wind, month]])[0]

# Example usage
if __name__ == "__main__":
    print('Predicted weather:', predict_weather(10, 2, 5, 3, 1))
