import pandas as pd
import sklearn
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, mean_squared_error, r2_score

df=pd.read_csv('Level2/car.csv')

x=df.drop(['Car_Name','Selling_Price'],axis=1)
y=df['Selling_Price']
x=pd.get_dummies(x,drop_first=True)

x_train, x_test, y_train, y_test = train_test_split(x,y,test_size=0.2,random_state=42)
scaler=StandardScaler()
scaled_x_train=scaler.fit_transform(x_train)
scaled_x_test=scaler.transform(x_test)

model=RandomForestRegressor(
    n_estimators=100,
    min_samples_split=2,
    max_depth=None,
    random_state=42
)

model.fit(scaled_x_train,y_train)

y_pred=model.predict(scaled_x_test)

mae=mean_absolute_error(y_test,y_pred)
mse=mean_squared_error(y_test,y_pred)
rmse=root_mean_squared_error(y_test,y_pred)
r2=r2_score(y_test,y_pred)

print(mae)
print(mse)
print(rmse)
print(r2)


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