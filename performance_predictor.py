import joblib
model = joblib.load("stud_model.pkl")
hours = int(input("enter number of hours studied:"))
previous = int(input("Enter the previous scores of the student:"))
extracurricular = int(input("Enter if student is in any extracurricular activities:"))
sleep = float(input("enter how much hours student has slept:"))
qp = int(input("Enter how many sample question papers student has solved:"))
result = model.predict([[hours,previous,extracurricular,sleep,qp]])
print(result)