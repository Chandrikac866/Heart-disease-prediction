
import numpy as np
from flask import Flask,request,render_template
import pickle
import pandas as pd

app=Flask(__name__)
model=pickle.load(open("model.pkl","rb"))
 
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict",methods=["POST"])
def predict():
    
    Age=request.form['Age']
    Gender=request.form['Gender']
    Blood_Pressure=request.form['Blood Pressure']
    Cholesterol_Level=request.form['Cholesterol Level']
    Exercise_Habits=request.form['Exercise Habits']
    Smoking=request.form['Smoking']
    Family_Heart_Disease=request.form['Family Heart Disease']
    Diabetes=request.form['Diabetes']
    High_Blood_Pressure=request.form['High Blood Pressure']
    Alcohol_Consumption=request.form['Alcohol Consumption']
    Stress_Level=request.form['Stress Level']
    Sleep_Hours=request.form['Sleep Hours']
    Sugar_Consumption=request.form['Sugar Consumption']
    Fasting_Blood_Sugar=request.form['Fasting Blood Sugar']
    
    data=pd.DataFrame({
        'Age':[Age],
        'Gender':[Gender],
        'Blood Pressure':[Blood_Pressure],
        'Cholesterol Level':[Cholesterol_Level],
        'Exercise Habits':[Exercise_Habits],
        'Smoking':[Smoking],
        'Family Heart Disease':[Family_Heart_Disease],
         'Diabetes':[Diabetes],
         'High Blood Pressure':[High_Blood_Pressure],
         'Alcohol Consumption':[Alcohol_Consumption],
         'Stress Level':[Stress_Level],
         'Sleep Hours':[Sleep_Hours],
         'Sugar Consumption':[Sugar_Consumption],
         'Fasting Blood Sugar':[Fasting_Blood_Sugar]

    })
    
    prediction=model.predict(data)
    return render_template("index.html",Prediction_text="The heart diease is {}".format(prediction))
 
if __name__=="__main__":
    app.run(debug=True)