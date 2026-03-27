import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as  sns


data = [
    {"customerID": "7590-VHVEG", "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No", "tenure": 1, "PhoneService": "No", "InternetService": "DSL", "Contract": "Month-to-month", "PaymentMethod": "Electronic check", "MonthlyCharges": 29.85, "TotalCharges": 29.85, "Churn": "No"},
    
    {"customerID": "5575-GNVDE", "gender": "Male", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No", "tenure": 34, "PhoneService": "Yes", "InternetService": "DSL", "Contract": "One year", "PaymentMethod": "Mailed check", "MonthlyCharges": 56.95, "TotalCharges": 1889.50, "Churn": "No"},
    
    {"customerID": "3668-QPYBK", "gender": "Male", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No", "tenure": 2, "PhoneService": "Yes", "InternetService": "DSL", "Contract": "Month-to-month", "PaymentMethod": "Mailed check", "MonthlyCharges": 53.85, "TotalCharges": 108.15, "Churn": "Yes"},
    
    {"customerID": "7795-CFOCW", "gender": "Male", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No", "tenure": 45, "PhoneService": "No", "InternetService": "Fiber optic", "Contract": "One year", "PaymentMethod": "Bank transfer", "MonthlyCharges": 42.30, "TotalCharges": 1840.75, "Churn": "No"},
    
    {"customerID": "9237-HQITU", "gender": "Female", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No", "tenure": 2, "PhoneService": "Yes", "InternetService": "Fiber optic", "Contract": "Month-to-month", "PaymentMethod": "Electronic check", "MonthlyCharges": 70.70, "TotalCharges": 151.65, "Churn": "Yes"},
    
    {"customerID": "9305-CDSKC", "gender": "Female", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No", "tenure": 8, "PhoneService": "Yes", "InternetService": "Fiber optic", "Contract": "Month-to-month", "PaymentMethod": "Electronic check", "MonthlyCharges": 99.65, "TotalCharges": 820.50, "Churn": "Yes"},
    
    {"customerID": "1452-KNGVK", "gender": "Male", "SeniorCitizen": 1, "Partner": "Yes", "Dependents": "Yes", "tenure": 60, "PhoneService": "Yes", "InternetService": "DSL", "Contract": "Two year", "PaymentMethod": "Credit card", "MonthlyCharges": 89.10, "TotalCharges": 5450.55, "Churn": "No"},
    
    {"customerID": "6713-OKOMC", "gender": "Female", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No", "tenure": 10, "PhoneService": "Yes", "InternetService": "DSL", "Contract": "Month-to-month", "PaymentMethod": "Electronic check", "MonthlyCharges": 29.75, "TotalCharges": 301.90, "Churn": "Yes"}
]


df = pd.DataFrame(data)


#data cleaning

df.drop("customerID", axis=1, inplace=True)

#convert carerigal to numerical

df = pd.get_dummies(df, drop_first=True)



x = df.drop("Churn_Yes", axis=1)
y = df["Churn_Yes"]


from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test = train_test_split(x,y, test_size=0.2, random_state=42)

from sklearn.ensemble import RandomForestClassifier
model = RandomForestClassifier()
model.fit(x_train,y_train)

y_pred = model.predict(x_test)
print(y_pred)


from sklearn.metrics import accuracy_score

acc = accuracy_score(y_test,y_pred)
print(acc)

sns.countplot(x="Churn", data=pd.DataFrame(data))
plt.title("churn distribution")
plt.show()
