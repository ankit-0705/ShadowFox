import pandas as pd

df=pd.read_csv("Level2/car.csv")

df.drop("Owner",axis=1,inplace=True)

df['Car_age']=2026-df['Year']

df.drop('Year',axis=1,inplace=True)

df.to_csv('Level2/car.csv',index=False)