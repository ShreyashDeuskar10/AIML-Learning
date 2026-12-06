import pandas as pd
from sklearn.linear_model import LinearRegression

data = pd.read_csv("Code2 - Copy.csv")
print(data.isnull().sum())
data = data.dropna()

features = data[["years"]]
targets = data["salary"]

model = LinearRegression()
model.fit(features.values, targets)

years = float(input("Enter years: "))
salary = model.predict([[years]])
print("salary is ",salary)
