# Implementation-of-Decision-Tree-Regressor-Model-for-Predicting-the-Salary-of-the-Employee

## AIM:
To write a program to implement the Decision Tree Regressor Model for Predicting the Salary of the Employee.

## Equipments Required:
1. Hardware – PCs
2. Anaconda – Python 3.7 Installation / Jupyter notebook

## Algorithm
1. Import the required libraries such as Pandas and Scikit-learn.
2. Create an employee dataset containing experience, age and salary details.
3. Separate the input features and target salary variable.
4. Split the dataset into training and testing datasets.
5. Create and train the Decision Tree Regressor model.
6. Predict the employee salary using the trained model.
7. Evaluate the model using Mean Squared Error (MSE) and R² score. 

## Program:
```

# Implementation of Decision Tree Regressor
# Model for Predicting Employee Salary

print("Program Started")

# Step 1: Import required libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, r2_score

print("Libraries Imported Successfully")

# Step 2: Create Employee Dataset
data = {
    'Experience': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'Age': [22, 24, 25, 28, 30, 32, 35, 38, 40, 45],
    'Salary': [20000, 25000, 30000, 35000, 40000,
               45000, 50000, 55000, 60000, 65000]
}

df = pd.DataFrame(data)

print("\nEmployee Dataset:")
print(df)

# Step 3: Separate input and output variables
X = df[['Experience', 'Age']]
y = df['Salary']

# Step 4: Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

print("\nDataset Split Successfully")

# Step 5: Create Decision Tree Regressor
model = DecisionTreeRegressor(random_state=42)

# Step 6: Train the model
model.fit(X_train, y_train)

print("Model Trained Successfully")

# Step 7: Predict Employee Salary
y_pred = model.predict(X_test)

print("\nActual Salaries:")
print(list(y_test))

print("\nPredicted Salaries:")
print(list(y_pred))

# Step 8: Evaluate the model
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nMean Squared Error:", mse)
print("R2 Score:", r2)

# Step 9: Predict salary for a new employee
new_employee = pd.DataFrame({
    'Experience': [5],
    'Age': [30]
})

predicted_salary = model.predict(new_employee)

print("\nNew Employee Details:")
print(new_employee)

print("Predicted Salary:", predicted_salary[0])

print("\nProgram Completed Successfully")

```

## Output:

![alt text](output/image.png)

## Result:
Thus the program to implement the Decision Tree Regressor Model for Predicting the Salary of the Employee is written and verified using python programming.