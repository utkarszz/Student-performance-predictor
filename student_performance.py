# Decision tree classifier(pass/fail prediction)


#Create Dataset

import pandas as pd

data = {
  "Study_Hours":
  [1,2,3,4,5,6,7,8,9,10],
  "Attendance":
  [50,60,65,70,75,80,85,90,95,100],
  "Sleep_Hours":
  [9,8,8,7,6,6,5,5,5,4],
  "Prev_Score":
  [40,45,50,55,60,65,70,75,80,85],
  "Pass":[0,0,0,0,1,1,1,1,1,1]
}

df = pd.DataFrame(data)
print(df)

#Train - test split
from sklearn.model_selection import train_test_split

X = df[["Study_Hours","Attendance","Sleep_Hours","Prev_Score"]]
Y= df["Pass"]

X_train, X_test,Y_train,Y_test = train_test_split(X,Y,test_size=0.2,random_state=42)

# Train Decision Tree Classifier
from sklearn.tree import DecisionTreeClassifier
model = DecisionTreeClassifier(criterion="entropy",random_state=42)
model.fit(X_train,Y_train)

# Evaluate Model
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

Y_pred = model.predict(X_test)

print("Accuracy:",accuracy_score(Y_test,Y_pred))
print("\nConfusion Matrix:\n",confusion_matrix(Y_test,Y_pred))
print("\nClassification Report:\n",classification_report(Y_test,Y_pred))

from sklearn import tree
import matplotlib.pyplot as plt

plt.figure(figsize=(12,6))
tree.plot_tree(model,feature_names=X.columns,class_names=["Fail","Pass"], filled=True)
plt.show()

# Decision tree regressor(Marks Prediction)

from sklearn.tree import DecisionTreeRegressor

# Data
data_reg = {
  "Hours_of_Study":
  [1,2,3,4,5,6,7,8,9,10],
  "Marks":
  [25,35,45,50,60,70,80,85,90,95]
  
}
df_reg = pd.DataFrame(data_reg)

# Feature & Target
X_reg = df_reg[["Hours_of_Study"]]
Y_reg = df_reg["Marks"]

# Split data
X_train_r, X_test_r, Y_train_r,Y_test_r = train_test_split(X_reg,Y_reg,test_size=0.2,random_state = 42)

# Model
reg_model = DecisionTreeRegressor(random_state=42)
reg_model.fit(X_train_r,Y_train_r)

# Prediction
Y_pred_r = reg_model.predict(X_test_r)

# Evaluation
print("\n===================================")
print(" Decision Tree Regressor Results ")
print("===================================")
print("Actual Marks:", Y_test_r.values)
print("Predicted Marks:", Y_pred_r)
print("Model Score (R^2):", reg_model.score(X_test_r, Y_test_r))

# Visualization
plt.figure(figsize=(8,5))
tree.plot_tree(reg_model,feature_names=["Hours_of_Study"],filled=True)
plt.title("Decision Tree Regressior-Marks Prediction")
plt.show()