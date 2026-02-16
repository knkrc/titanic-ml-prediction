# 🚢 Titanic Survival Prediction (Machine Learning)

This project is a Machine Learning model that predicts whether passengers on the famous Titanic voyage survived or not, based on features such as age, gender, and ticket class.

## 🎯 About the Project
In this study, an end-to-end data analysis and modeling process was performed using **Python** and data science libraries.
* **Dataset:** Kaggle Titanic Dataset
* **Goal:** To predict the `Survived` variable (0 or 1).

## 🛠️ Technologies Used
* **Python 3.9**
* **Pandas & NumPy:** Data manipulation and cleaning.
* **Seaborn & Matplotlib:** Data visualization (EDA).
* **Scikit-Learn:** Machine Learning models (Logistic Regression and Random Forest).

## 📊 Exploratory Data Analysis (EDA) Results
The analysis revealed several key insights regarding survival rates:
1. **Gender Effect:** Women had a much higher survival rate than men. (The "Women and children first" rule is clearly visible in the data).
2. **Class Distinction:** 1st Class (Wealthy) passengers had a significantly higher chance of survival compared to 3rd Class passengers.
3. **Age Factor:** Younger passengers and children showed a higher tendency to survive.

## 🤖 Model Performance
**Logistic Regression** and **Random Forest** algorithms were compared during the model development process.

* **Random Forest Accuracy:** ~%75.93%
* **Logistic Regression Accuracy:** ~%79.32
* **Most Important Features:** The model relied heavily on `Sex` (Gender), `Age`, and `Fare` (Ticket Price) when making decisions.

## 🚀 Installation & Usage
To run this project on your local machine:

1. Clone the repository:
   ```bash
   git clone [https://github.com/knkrc/titanic-ml-prediction.git](https://github.com/knkrc/titanic-ml-prediction.git)