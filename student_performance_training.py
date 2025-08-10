import pandas as pd
import sklearn.neighbors as knn
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
import joblib
mydata = pd.read_csv("Student_Performance.csv")
le = LabelEncoder()
mydata["ex_encoded"] = le.fit_transform(mydata[["Extracurricular_Activities"]])
x = mydata[["Hours_Studied","Previous_Scores","ex_encoded","Sleep_Hours","Sample_Question_Papers_Practiced"]]
y = mydata[["Performance_Index"]]
x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.49)
print(x_train)
print(y_train)
model = knn.KNeighborsClassifier(n_neighbors=3)
model.fit(x_train,y_train)
y_pred = model.predict(x_test)
acc = accuracy_score(y_pred,y_test)*100
print("Accuracy is:",round(acc))
joblib.dump(model,"stud_model.pkl")
print("Traing is complete and model has been created")