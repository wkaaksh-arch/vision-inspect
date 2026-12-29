# 보스턴 주택 가격 데이터(1978년 발표, 506개 지역)를 boston.csv 에서 읽는다.
import numpy as np
import pandas as pd


class _Bunch(dict):
    __getattr__ = dict.__getitem__


def load_boston(return_X_y=False):
    df = pd.read_csv("boston.csv")
    X = df.drop(columns="MEDV").to_numpy()
    y = df["MEDV"].to_numpy()
    if return_X_y:
        return X, y
    return _Bunch(data=X, target=y, feature_names=np.array(df.columns[:-1]))
