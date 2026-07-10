import pandas as pd

df=pd.read_csv("Level1/HousingData.csv")

cols = ["CRIM", "ZN", "INDUS", "CHAS", "AGE", "LSTAT"]

for col in cols:
    df[col] = df[col].fillna(df[col].median())

print(df.isnull().sum())

df.to_csv('Level1/HousingData.csv',index=False)