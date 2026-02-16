# TITANIC SURVIVAL PREDICTION
# This project uses the Random Forest and Logistic Regression algorithm to predict the survival rate of passengers.

# LIBRARIES

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score


# DATA READING

df = pd.read_csv("train.csv")
df.head()
# df.info()


# GRAPHICS

#sex
df.groupby("Sex")["Survived"].mean()

sns.countplot(x= "Survived", hue= "Sex", data= df)
plt.title("Survival numbers by gender")
# plt.show()

#ticket class
df.groupby("Pclass")["Survived"].mean()

sns.countplot(x= "Survived", hue= "Pclass", data= df)
plt.title("Survival numbers by ticket class (1= Lux, 3= Economic)")
# plt.show()


# DATA PREPROCESSING

#filling NaN values
df["Age"] = df["Age"].fillna(df["Age"]).mean()

#ohe
sex = pd.get_dummies(df["Sex"], drop_first= True).astype(int)
embarked = pd.get_dummies(df["Embarked"], drop_first= True).astype(int)


#concat tables
df.drop(["Sex", "Embarked", "Name", "Ticket", "Cabin"], axis= 1, inplace= True)
df = pd.concat([df, sex, embarked], axis= 1)


# TEST-TRAIN

X = df.drop(["Survived", "PassengerId"], axis= 1)
y = df["Survived"]

#backward elimination
X = df.drop(["Survived", "PassengerId", "Q", "Parch", "Fare"], axis= 1)

#splitting
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size= 0.33, random_state= 101)


# FITTING

#logistic regression model
lr = LogisticRegression(max_iter= 1000)
lr.fit(X_train, y_train)

#predict logistic regression
lr_pred = lr.predict(X_test)
print("--- Logistic Model Performance Report ---")
print(classification_report(y_test, lr_pred))
print(f"Accuracy Score: %{accuracy_score(y_test, lr_pred)*100:.2f}")

print("*" * 70)


#random forest
rfc = RandomForestClassifier(n_estimators= 100, random_state= 101)
rfc.fit(X_train, y_train)

#predict random forest
rfc_pred = rfc.predict(X_test)
print("--- Random Forest Model Performance Report ---")
print(classification_report(y_test, rfc_pred))
print(f"Accuracy Score: %{accuracy_score(y_test, rfc_pred)*100:.2f}")

# FEATURE IMPORTANCE

feature_imp = pd.Series(rfc.feature_importances_, index=X_train.columns).sort_values(ascending=False)
print("\n--- Which Feature is How Important?? ---")
print(feature_imp)




























