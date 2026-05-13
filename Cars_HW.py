import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

# Question1:
cars = pd.read_csv("cars.csv")

print("Question 1")
print(cars.head())

origin_counts = cars.groupby("Origin").size()

print("\n1.groupby function: cars for each Origin.")
print(origin_counts)

#barchart
plt.figure(figsize=(8, 6))

bars = plt.bar(origin_counts.index, origin_counts.values)

plt.title("Number of Cars by Origin")
plt.xlabel("Origin")
plt.ylabel("Number of Cars")

for bar in bars:
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height,
        str(height),
        ha="center",
        va="bottom" )

plt.tight_layout()
plt.show()

#missing values
missing_values = cars.isnull().sum()

print("\nmissing values")
print(missing_values)


# missing values
missing_values = cars.isnull().sum()

print("\nmissing values by column")
print(missing_values)


#question2:

mpg_4 = cars[cars["Cylinders"] == 4]["MPG_City"].dropna()
mpg_6 = cars[cars["Cylinders"] == 6]["MPG_City"].dropna()
mpg_8 = cars[cars["Cylinders"] == 8]["MPG_City"].dropna()

f_statistic, p_value = stats.f_oneway(mpg_4, mpg_6, mpg_8)

print("F-statistic:", f_statistic)
print("p-value:", p_value)



# 3. Horsepower and weight used to predict city fuel efficiency.
regression_data = cars[["Horsepower", "Weight", "MPG_City"]].dropna()

X = regression_data[["Horsepower", "Weight"]]
y = regression_data["MPG_City"]

model = LinearRegression()
model.fit(X, y)

predicted_mpg = model.predict(X)

r_squared = r2_score(y, predicted_mpg)
mae = mean_absolute_error(y, predicted_mpg)
mse = mean_squared_error(y, predicted_mpg)
rmse = np.sqrt(mse)

print("\n3. Predicting City Fuel Efficiency")
print("Intercept:", model.intercept_)
print("Horsepower coefficient:", model.coef_[0])
print("Weight coefficient:", model.coef_[1])
print("R-squared:", r_squared)
print("Mean Absolute Error:", mae)
print("Mean Squared Error:", mse)
print("Root Mean Squared Error:", rmse)