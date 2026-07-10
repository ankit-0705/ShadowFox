import sklearn
import pandas as pd
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

models=[LinearRegression(),DecisionTreeRegressor(),RandomForestRegressor()]

df=pd.read_csv('Level1/HousingData.csv')
x=df.drop('MEDV',axis=1)
y=df['MEDV']

for model in models:
    score=cross_val_score(
        model,
        x,
        y,
        cv=5,
        scoring="r2"
    )

    print(f"Average score of the {model}:")
    print(score)
    print("Average score",score.mean())
    print()