from flask import Flask, render_template, request
import pickle
import numpy as np
import csv
import os

app = Flask(__name__)

with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

HISTORY_FILE = 'history.csv'

if not os.path.exists(HISTORY_FILE):
    with open(HISTORY_FILE, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Math', 'Reading', 'Writing', 'Result'])

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    math = float(request.form['math'])
    reading = float(request.form['reading'])
    writing = float(request.form['writing'])
    
    prediction = model.predict([[0, 0, 0, 1, 1, math, reading, writing]])
    result = prediction[0]
    
    with open(HISTORY_FILE, 'a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([math, reading, writing, result])
    
    return render_template('index.html', result=result)

@app.route('/history')
def show_history():
    history = []
    with open(HISTORY_FILE, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            history.append(row)
    return render_template('history.html', history=history)

if __name__ == '__main__':
    app.run(debug=True)