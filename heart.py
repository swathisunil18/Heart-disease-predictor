import pandas as pd
import sklearn.neighbors as knn
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


mydata = pd.read_csv("heart.csv")
x= mydata[["age","sex","cp","trestbps","chol","fbs","restecg","thalach","exang","oldpeak","slope","ca","thal"]]
y =mydata[["target"]]

x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2)

model = knn.KNeighborsClassifier(n_neighbors=2)
model.fit(x_train,y_train)
y_pred = model.predict(x_test)
print("Accuracy sccore =", accuracy_score(y_test,y_pred))

age = int(input("Enter your age: "))
sex = int(input("Enter your gender(male=1,female=0): "))
cp = int(input("Enter your cp: "))
trestbps = int(input("Enter your trestbps: "))
chol = int(input("Enter your chol: "))
fbs = int(input("Enter your fbs: "))
restecg = int(input("Enter your restecg: "))
thalach = int(input("Enter your thalach: "))
exang = int(input("Enter your exang: "))
oldpeak = int(input("Enter your oldpeak: "))
slope = int(input("Enter your slpe: "))
ca = int(input("Enter your ca: "))
thal = int(input("Enter your thal: "))


res = model.predict([[age,sex,cp,trestbps,chol,fbs,restecg,thalach,exang,oldpeak,slope,ca,thal]])

if (res[0] == 1):
    print("You have heart disease")
else:
    print("You dont have Heart disease")


   # 53,1,0,140,203,1,0,155,1,3.1,0,0,3,0