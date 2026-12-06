import pandas as pd
from matplotlib import pyplot as plt
from sklearn.linear_model import LinearRegression

data = pd.read_csv("Code2 - Copy.csv")
data = data.dropna()

features = data[["years"]]
targets = data["salary"]

model = LinearRegression()
model.fit(features.values, targets)

years= data["years"]
salary= data["salary"]

plt.figure(figsize = (10,5))
plt.title("Google SDE")
plt.scatter(years, salary)
plt.xlabel("Years")
plt.ylabel("Salary")
plt.plot(years,model.predict(features.values))
plt.show()
