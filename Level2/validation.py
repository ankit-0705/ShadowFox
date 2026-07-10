import pandas as pd
import sklearn 
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

df=pd.read_csv('Level2/car.csv')

x=df.drop(['Car_Name','Selling_Price'],axis=1)
y=df['Selling_Price']
x=pd.get_dummies(x,drop_first=True)

x_train, x_test, y_train, y_test = train_test_split(x,y,test_size=0.2,random_state=42)
scaler=StandardScaler()
scaled_x_train=scaler.fit_transform(x_train)
scaled_x_test=scaler.transform(x_test)

models=[LinearRegression(), DecisionTreeRegressor(), RandomForestRegressor()]

for _ in models:
    score=cross_val_score(
        _,
        scaled_x_train,
        y_train,
        cv=5,
        scoring='r2'
    )
    print(score)
    print(score.mean())
    print()