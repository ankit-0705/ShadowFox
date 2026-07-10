import pandas as pd
import matplotlib.pyplot as plt
import sklearn
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

df=pd.read_csv('Level1/HousingData.csv')
x=df.drop('MEDV',axis=1)
y=df['MEDV']

scaler=StandardScaler()
x_train, x_test, y_train, y_test = train_test_split(x,y,test_size=0.2,random_state=42)
scaled_x_train=scaler.fit_transform(x_train)
scaled_x_test=scaler.transform(x_test)

model=RandomForestRegressor(
    n_estimators=300,
    min_samples_split=2,
    max_depth=10,
    random_state=42
)

model.fit(scaled_x_train, y_train)

y_pred=model.predict(scaled_x_test)

mae=mean_absolute_error(y_test,y_pred)
mse=mean_squared_error(y_test,y_pred)
rmse=mse**0.5
r2score=r2_score(y_test,y_pred)

print("mae",mae)
print("mse",mse)
print("rmse",rmse)
print("r2",r2score)

plt.figure(figsize=(6,6))
plt.scatter(y_test,y_pred)
plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    color='red'
)

plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted")
plt.show()