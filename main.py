import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


try:
    df = pd.read_csv(r"C:\Users\ANUPAM BHARTI\Downloads\house-prices-advanced-regression-techniques\train.csv")
    
    print("Kaggle Dataset successfully load ho gaya hai!\n")
except FileNotFoundError:
    print(
        "Error: 'train.csv' file nahi mili. Kaggle se train.csv download karke folder me rakhein.\n"
    )
    exit()



X = df[["GrLivArea", "BedroomAbvGr", "FullBath"]]  
y = df["SalePrice"]  

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


model = LinearRegression()
model.fit(X_train, y_train)
print("Model ki training successfully poori ho gayi hai.\n")


y_pred = model.predict(X_test)


mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("--- Model Evaluation ---")
print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"R-squared (Accuracy Score): {r2:.2f}\n")


print("--- Custom Price Prediction ---")
naya_ghar = np.array([[2000, 3, 2]])
predicted_price = model.predict(naya_ghar)

print(
    f"2000 SqFt, 3 Bedrooms, 2 Bathrooms wale ghar ki estimated price hai: ${predicted_price[0]:,.2f}"
)
import matplotlib.pyplot as plt


plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, color='blue', alpha=0.5, label='Aapke Model ki Predictions')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color='red', linewidth=2, label='Perfect Line')
plt.title('House Price Prediction: Actual vs Predicted')
plt.xlabel('Actual Price ($)')
plt.ylabel('Predicted Price ($)')
plt.legend()
plt.grid(True)
plt.show()  