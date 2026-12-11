import pickle

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from pickle import *

data = pd.read_csv("Code3 (1).csv")

features = data[["area","bedrooms"]]
target = data["price"]

x_train, x_test, y_train, y_test = train_test_split(features.values, target, random_state = 42)
print(x_train)
print(y_train)

model = LinearRegression()
model.fit(x_train, y_train)

training_score = model.score(x_train, y_train)
print(training_score*100)

test_score = model.score(x_test, y_test)
print(test_score*100)

f = open("Manish.pkl", "wb")
dump(model, f)
f.close()