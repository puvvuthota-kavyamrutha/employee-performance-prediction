from flask import Flask, render_template, request
import pickle
import numpy as np
import io
import base64
import matplotlib.pyplot as plt

app = Flask(__name__)

# Load preferred model (Random Forest is usually best)
model = pickle.load(open('model_rf.pkl', 'rb'))

@app.route("/")
def index():
    return render_template('home.html')

@app.route("/about")
def about():
    return render_template('about.html')

@app.route("/predict")
def predict_page():
    return render_template('predict.html')

@app.route("/submit")
def submit_page():
    return render_template('submit.html')

@app.route("/pred", methods=['POST'])
def predict():
    # Collect form data
    try:
        quarter = request.form['quarter']
        department = request.form['department']
        day = request.form['day']
        team = request.form['team']
        targeted_productivity = request.form['targeted_productivity']
        smv = request.form['smv']
        over_time = request.form['over_time']
        incentive = request.form['incentive']
        idle_time = request.form['idle_time']
        idle_men = request.form['idle_men']
        no_of_style_change = request.form['no_of_style_change']
        no_of_workers = request.form['no_of_workers']
        month = request.form['month']
    except KeyError:
        return "Error: Missing input fields in form!"

    # Prepare input for prediction
    features = [[
        int(quarter), int(department), int(day), int(team),
        float(targeted_productivity), float(smv), int(over_time), int(incentive),
        float(idle_time), int(idle_men), int(no_of_style_change),
        float(no_of_workers), int(month)
    ]]

    # Predict
    prediction = model.predict(features)[0]

    # Interpret result
    if prediction <= 0.3:
        text = 'The employee is Averagely Productive.'
    elif 0.3 < prediction <= 0.8:
        text = 'The employee is Medium Productive.'
    else:
        text = 'The employee is Highly Productive.'

    # Generate graphs
    graphs = []

    def add_plot(plt_func):
        buf = io.BytesIO()
        plt_func()
        plt.savefig(buf, format='png')
        buf.seek(0)
        img = base64.b64encode(buf.getvalue()).decode('utf-8')
        buf.close()
        graphs.append(img)
        plt.close()

    # Bar chart
    add_plot(lambda: (
        plt.bar(['Targeted Productivity', 'SMV', 'Over Time', 'Idle Time'],
                [float(targeted_productivity), float(smv), float(over_time), float(idle_time)],
                color=['blue', 'green', 'red', 'orange']),
        plt.title('Employee Productivity Parameters')
    ))

    # Line plot
    add_plot(lambda: (
        plt.plot(['Targeted Productivity', 'SMV', 'Over Time', 'Idle Time'],
                 [float(targeted_productivity), float(smv), float(over_time), float(idle_time)],
                 marker='o'),
        plt.title('Line Plot of Employee Parameters')
    ))

    # Pie chart
    add_plot(lambda: (
        plt.pie([float(targeted_productivity), float(smv), float(over_time), float(idle_time)],
                labels=['Targeted Productivity', 'SMV', 'Over Time', 'Idle Time'],
                autopct='%1.1f%%'),
        plt.title('Pie Chart of Employee Parameters')
    ))

    return render_template('submit.html', prediction_text=text, graphs=graphs)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=True)
