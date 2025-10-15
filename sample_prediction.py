import joblib

# Load the trained model
clf = joblib.load('weather_condition_predictor.joblib')

def predict_weather(temp_max, temp_min, precipitation, wind, month):
    return clf.predict([[temp_max, temp_min, precipitation, wind, month]])[0]

if __name__ == "__main__":
    try:
        temp_max = float(input("Enter max temperature (°C): "))
        temp_min = float(input("Enter min temperature (°C): "))
        precipitation = float(input("Enter precipitation (mm): "))
        wind = float(input("Enter wind speed (m/s): "))
        month = int(input("Enter month (1-12): "))
        result = predict_weather(temp_max, temp_min, precipitation, wind, month)
        print(f"Predicted Weather: {result}")
    except Exception as e:
        print(f"Error: {e}")
