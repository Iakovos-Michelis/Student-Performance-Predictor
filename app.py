from flask import Flask, render_template, request
import pickle
import numpy as np
import csv
import os

app = Flask(__name__)

# Load the trained model
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

# CSV file to store prediction history
HISTORY_FILE = 'history.csv'

# Create history file if it doesn't exist
if not os.path.exists(HISTORY_FILE):
    with open(HISTORY_FILE, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Math', 'Reading', 'Writing', 'Result'])

# Home page
@app.route('/')
def home():
    return render_template('index.html')

# Prediction route
@app.route('/predict', methods=['POST'])
def predict():
    # Get scores from the form
    math = float(request.form['math'])
    reading = float(request.form['reading'])
    writing = float(request.form['writing'])
    
    # Make prediction using the model
    prediction = model.predict([[0, 0, 0, 1, 1, math, reading, writing]])
    result = prediction[0]
    
    # Save prediction to history file
    with open(HISTORY_FILE, 'a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([math, reading, writing, result])
    
    return render_template('index.html', result=result)

# History page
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