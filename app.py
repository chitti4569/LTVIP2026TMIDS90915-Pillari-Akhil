import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, render_template
import joblib

app = Flask(__name__)
model = joblib.load('model.save')
trans = joblib.load('transform.save')

@app.route('/')
def predict():
    return render_template('Manual_predict.html')

@app.route('/y_predict', methods=['POST'])
def y_predict():

    feature_cols = ['ambient', 'coolant', 'u_d', 'u_q',
                    'motor_speed', 'i_d', 'i_q']

    input_values = [float(x) for x in request.form.values()]

    input_df = pd.DataFrame([input_values], columns=feature_cols)

    scaled_array = trans.transform(input_df)

    scaled_df = pd.DataFrame(scaled_array, columns=feature_cols)

    prediction = model.predict(scaled_df)

    return render_template(
        'Manual_predict.html',
        prediction_text="Permanent Magnet surface temperature: {:.6f}".format(float(prediction[0]))
    )

if __name__ == '__main__':
    app.run(host='0.0.0.0', debug=True)