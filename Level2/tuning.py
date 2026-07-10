import pandas as pd
import sklearn
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.ensemble import RandomForestRegressor

df=pd.read_csv('Level2/car.csv')

x=df.drop(['Car_Name','Selling_Price'],axis=1)
y=df['Selling_Price']
x=pd.get_dummies(x,drop_first=True)

x_train, x_test, y_train, y_test = train_test_split(x,y,test_size=0.2,random_state=42)
scaler=StandardScaler()
scaled_x_train=scaler.fit_transform(x_train)
scaled_x_test=scaler.transform(x_test)

model=RandomForestRegressor(random_state=42)

param_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth': [5, 10, None],
    'min_samples_split': [2, 5, 10]
}

random_search=RandomizedSearchCV(
    estimator=model,
    param_distributions=param_grid,
    n_iter=20,
    cv=5,
    scoring='r2',
    random_state=42,
    n_jobs=-1
)

random_search.fit(scaled_x_train,y_train)

print(random_search.best_params_)
