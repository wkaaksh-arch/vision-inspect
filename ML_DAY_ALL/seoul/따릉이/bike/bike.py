from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.tree import DecisionTreeRegressor
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")
submission = pd.read_csv("submission.csv")


#print(train.shape)
train.head(5)
#train.info()
#train.describe().round(2).T
#train.sort_values(by='hour')
#train[['hour', 'count']].sort_values('hour')
#train.groupby('hour')['count'].describe().round(2)
#train.isnull().sum()
#test.isnull().sum()

cols = ['hour_bef_ozone', 'hour_bef_pm10', 'hour_bef_pm2.5']
train[cols].isnull().value_counts()
train.groupby('hour')[cols].agg(lambda x: x.isnull().sum())

mean_0 = train[train['hour'] == 0][cols].mean()
mean_2 = train[train['hour'] == 2][cols].mean()
mean_1 = (mean_0 + mean_2) / 2
print(mean_1)
mask = train['hour'] == 1
train.loc[mask, cols] = train.loc[mask, cols].fillna(mean_1)
print(train.isnull().sum())

num_cols = [
    'hour_bef_temperature',
    'hour_bef_windspeed',
    'hour_bef_humidity',
    'hour_bef_visibility',
    'hour_bef_ozone',
    'hour_bef_pm10',
    'hour_bef_pm2.5']
hour_median = train.groupby('hour')[num_cols].transform('median')
train[num_cols] = train[num_cols].fillna(hour_median)
rain_mode = train['hour_bef_precipitation'].mode()[0]

train['hour_bef_precipitation'] = train['hour_bef_precipitation'].fillna(rain_mode)
print(train.isnull().sum())
print(train.isnull().sum().sum())