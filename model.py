import pandas as pd
import numpy as np
import pickle
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
data=pd.read_csv("heart_disease.csv")
data.drop(columns=['BMI','High LDL Cholesterol','Triglyceride Level','CRP Level','Homocysteine Level','Low HDL Cholesterol'],inplace=True)
data.dropna(inplace=True)
print(data)
transformer=ColumnTransformer(transformers=[
    ('dis',OneHotEncoder(sparse_output=False,drop='first'),['Gender','Exercise Habits','Smoking','Family Heart Disease','Diabetes',
                                                      'High Blood Pressure','Alcohol Consumption',
                                                     'Stress Level','Sugar Consumption'])

],remainder='passthrough')
model=Pipeline(steps=[
    ('transformer',transformer),
    ('svr',SVC(kernel='rbf',gamma=0.01))
])
x=data.iloc[:,:-1]
y=data['Heart Disease Status']
x_train,x_test,y_train,y_test=train_test_split(x,y,random_state=42,test_size=0.2)
model.fit(x_train,y_train)

model.score(x_train,y_train)*100,model.score(x_test,y_test)*100
pickle.dump(model,open('model.pkl','wb'))