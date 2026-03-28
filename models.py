# Raw employee dataset
data = [
    {"EmployeeID": 1, "Age": 28, "Department": "Sales", "JobSatisfaction": 3, "YearsAtCompany": 2, "Attrition": 0},
    {"EmployeeID": 2, "Age": 45, "Department": "HR", "JobSatisfaction": 2, "YearsAtCompany": 10, "Attrition": 1},
    {"EmployeeID": 3, "Age": 30, "Department": "IT", "JobSatisfaction": 4, "YearsAtCompany": 5, "Attrition": 0},
    {"EmployeeID": 4, "Age": 25, "Department": "Sales", "JobSatisfaction": 1, "YearsAtCompany": 1, "Attrition": 1},
    {"EmployeeID": 5, "Age": 50, "Department": "Finance", "JobSatisfaction": 3, "YearsAtCompany": 20, "Attrition": 0},
    {"EmployeeID": 6, "Age": 38, "Department": "IT", "JobSatisfaction": 2, "YearsAtCompany": 8, "Attrition": 1},
]

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix


df = pd.DataFrame(data)

le = LabelEncoder()
df["Department"] = le.fit_transform(df["Department"])

# Features and target
X = df[["Age", "Department", "JobSatisfaction", "YearsAtCompany"]]
y = df["Attrition"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)


model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train,y_train)

y_pred = model.predict(X_test)



print(f"Accuracy: {accuracy_score(y_test, y_pred)*100:.2f}%")
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Test new employee
new_employee = pd.DataFrame([{"Age": 29, "Department": le.transform(["Sales"])[0], "JobSatisfaction": 2, "YearsAtCompany": 3}])
prediction = model.predict(new_employee)
print("Employee likely to leave!" if prediction[0]==1 else "Employee likely to stay!")
