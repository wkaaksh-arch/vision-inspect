# %% 1. 따릉이 대여량 예측하기
# bike 폴더에서 위부터 한 칸씩 실행해 보자.
# 목표는 시간과 날씨를 보고 대여량(count)을 맞히는 것이다.

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")
submission = pd.read_csv("submission.csv")


# %% 2. 세 파일은 어떻게 다를까?
# shape는 (행 수, 열 수), head()는 처음 5행을 보여 준다.
print("학습 데이터", train.shape)
print(train.head())

print("예측할 데이터", test.shape)
print(test.head())

print("제출 양식", submission.shape)
print(submission.head())

# train에는 정답인 count가 있다. test에는 어떤 열이 빠져 있을까?
print(train.columns)
print(test.columns)


# %% 3. 언제 많이 빌릴까?
# 같은 시간끼리 묶고 대여량의 평균을 구한다.
print(train.groupby("hour")["count"].mean().round(1))

# 1시간 전 강수 여부가 0이면 비가 안 왔고 1이면 비가 왔다.
print(train.groupby("hour_bef_precipitation")["count"].mean().round(1))


# %% 4. 어떤 열에 빈칸이 있을까?
print("학습 데이터의 열별 결측치")
print(train.isnull().sum())
print("예측할 데이터의 열별 결측치")
print(test.isnull().sum())


# %% 5. 문제(X)와 정답(y) 나누기
# id는 행 번호이고 count는 정답이므로 문제에서 뺀다.
X = train.drop(columns=["id", "count"])
y = train["count"]
X_test = test.drop(columns=["id"])

# train의 80%로 공부하고 나머지 20%로 시험을 본다.
# test는 정답이 없어서 채점할 수 없으므로 마지막에 사용한다.
X_tr, X_val, y_tr, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print("학습용", X_tr.shape)
print("검증용", X_val.shape)


# %% 6. 빈칸 채우기
# 비가 왔는지는 가장 자주 나온 값으로 채운다.
# 검증용 데이터를 미리 보지 않도록 학습용에서만 값을 구한다.
rain = "hour_bef_precipitation"
rain_mode = X_tr[rain].mode()[0]
print("강수 여부 최빈값", rain_mode)

X_tr[rain] = X_tr[rain].fillna(rain_mode)
X_val[rain] = X_val[rain].fillna(rain_mode)

# 나머지 빈칸은 각 열의 중앙값으로 채운다.
median = X_tr.median()
X_tr = X_tr.fillna(median)
X_val = X_val.fillna(median)

print("학습용에 남은 빈칸", X_tr.isnull().sum().sum())
print("검증용에 남은 빈칸", X_val.isnull().sum().sum())


# %% 7. 결정트리로 학습하고 예측하기
# max_depth는 나무의 최대 깊이이다. 깊을수록 조건을 더 잘게 나눌 수 있다.
model = DecisionTreeRegressor(max_depth=5, random_state=42)
model.fit(X_tr, y_tr)
pred = model.predict(X_val)

print("실제 대여량", y_val.values[:5])
print("예측 대여량", pred[:5].round(1))


# %% 8. 예측이 얼마나 틀렸을까?
# 실제값과 예측값의 차이를 제곱해서 평균을 낸 뒤 제곱근을 구한다.
# RMSE는 0에 가까울수록 좋다.
mse = mean_squared_error(y_val, pred)
rmse = np.sqrt(mse)
print("검증 RMSE", round(rmse, 2))

# 연습 : 7번의 max_depth를 3, 5, 10으로 바꿔 가며 7~8번을 실행해 보자.
# 어떤 깊이에서 RMSE가 가장 작았을까?


# %% 9. 전체 데이터로 다시 학습하고 test 예측하기
# 이제 검증까지 끝났으니 train 전체에서 최빈값과 중앙값을 다시 구한다.
rain_mode = X[rain].mode()[0]
X[rain] = X[rain].fillna(rain_mode)
X_test[rain] = X_test[rain].fillna(rain_mode)

median = X.median()
X = X.fillna(median)
X_test = X_test.fillna(median)

model.fit(X, y)
submission["count"] = model.predict(X_test)
print(submission.head())
print(submission.shape)

# 저장하려면 아래 줄의 맨 앞 #을 지우고 실행한다.
# submission.to_csv("bike_lhs_result.csv", index=False)
