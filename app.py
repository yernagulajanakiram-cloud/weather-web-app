from flask import Flask, render_template, request
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

app = Flask(__name__)

# ===============================
# LOAD & TRAIN MODEL (ONCE)
# ===============================
data = pd.read_csv(r"C:/Users/yerna/Downloads/weather set/weather data.csv")

data['date'] = pd.to_datetime(data['date'])
data['month'] = data['date'].dt.month
data['day'] = data['date'].dt.day
data['day_of_year'] = data['date'].dt.dayofyear

X = data[['month', 'day', 'day_of_year']]

targets = {
    "precipitation": "mm",
    "wind": "m/s",
    "temp_min": "°C",
    "temp_max": "°C"
}

models = {}
for target in targets:
    model = LinearRegression()
    model.fit(X, data[target])
    models[target] = model

# ===============================
# ROUTES
# ===============================
@app.route("/", methods=["GET", "POST"])
def index():
    predictions = {}
    selected_date = ""

    if request.method == "POST":
        selected_date = request.form["date"]
        input_date = pd.to_datetime(selected_date)

        date_features = np.array([[
            input_date.month,
            input_date.day,
            input_date.dayofyear
        ]])

        for target, unit in targets.items():
            value = models[target].predict(date_features)[0]
            predictions[target] = f"{value:.2f} {unit}"

    return render_template("index.html",
                           predictions=predictions,
                           selected_date=selected_date)

if __name__ == "__main__":
    app.run(debug=True)
