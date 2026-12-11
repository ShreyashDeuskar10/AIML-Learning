from pickle import *

f = open("Manish.pkl", "rb")
model = load(f)
f.close()

area = float(input("Enter area: "))
bedrooms = int(input("Enter bedrooms: "))

ans = model.predict([[area, bedrooms]])
print("The ans is",ans)