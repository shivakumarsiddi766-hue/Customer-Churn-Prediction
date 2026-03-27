import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Raw data
data = [
    {"Gender": "Male", "Married": "Yes", "Dependents": 0, "Education": "Graduate", "Self_Employed": "No", "ApplicantIncome": 5000, "CoapplicantIncome": 0, "LoanAmount": 200, "Loan_Amount_Term": 360, "Credit_History": 1, "Property_Area": "Urban", "Loan_Status": "Y"},
    {"Gender": "Female", "Married": "No", "Dependents": 0, "Education": "Not Graduate", "Self_Employed": "No", "ApplicantIncome": 3000, "CoapplicantIncome": 1500, "LoanAmount": 100, "Loan_Amount_Term": 360, "Credit_History": 1, "Property_Area": "Rural", "Loan_Status": "N"},
    {"Gender": "Male", "Married": "Yes", "Dependents": 1, "Education": "Graduate", "Self_Employed": "Yes", "ApplicantIncome": 4000, "CoapplicantIncome": 0, "LoanAmount": 150, "Loan_Amount_Term": 360, "Credit_History": 0, "Property_Area": "Semiurban", "Loan_Status": "N"},
    {"Gender": "Female", "Married": "Yes", "Dependents": 2, "Education": "Graduate", "Self_Employed": "No", "ApplicantIncome": 6000, "CoapplicantIncome": 0, "LoanAmount": 250, "Loan_Amount_Term": 360, "Credit_History": 1, "Property_Area": "Urban", "Loan_Status": "Y"},
    {"Gender": "Male", "Married": "No", "Dependents": 0, "Education": "Not Graduate", "Self_Employed": "No", "ApplicantIncome": 3500, "CoapplicantIncome": 1200, "LoanAmount": 120, "Loan_Amount_Term": 180, "Credit_History": 0, "Property_Area": "Rural", "Loan_Status": "N"},
]

df = pd.DataFrame(data)


le = LabelEncoder()
for col in ["Gender", "Married", "Education", "Self_Employed", "Property_Area", "Loan_Status"]:
    df[col] = le.fit_transform(df[col])


x = df.drop("Loan_Status", axis=1)
y = df["Loan_Status"]


x_train,x_test,y_train,y_test = train_test_split(x,y, test_size=0.01, random_state=42)

model = LogisticRegression()
model.fit(x_train,y_train)

y_pred = model.predict(x_test)

print("predicted data:", y_pred)


acc = accuracy_score(y_test,y_pred)
print("accuracy:", acc)



new_application = pd.DataFrame([{
    "Gender": "Male",
    "Married": "No",
    "Dependents": 0,
    "Education": "Graduate",
    "Self_Employed": "No",
    "ApplicantIncome": 4000,
    "CoapplicantIncome": 0,
    "LoanAmount": 150,
    "Loan_Amount_Term": 360,
    "Credit_History": 1,
    "Property_Area": "Urban"
}])


for col in ["Gender", "Married", "Education", "Self_Employed", "Property_Area"]:
    new_application[col] = le.fit_transform(new_application[col])

prediction = model.predict(new_application)
print("loan approved" if prediction[0] == 1 else "loan rejected")