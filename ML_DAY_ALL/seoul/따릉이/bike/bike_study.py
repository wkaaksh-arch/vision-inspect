# %% [markdown]
# # 따릉이 대여량 예측 복습장
# VS Code에서 위부터 셀 단위로 실행한다. 먼저 질문에 답해 보고 출력과 대조한다.
# 전체 실행은 검증과 제출표 미리보기까지 진행한다. 원본 CSV는 변경하지 않는다.
#
# ## 0. 코딩 전에 한글로 정리하기
# 1. 무엇을 맞힐까? 각 행의 시간대에 따릉이를 몇 대 빌렸는지(count) 예측한다.
#    숫자의 크기가 중요하므로 회귀 문제다. 검증 RMSE가 작을수록 좋다.
# 2. 무엇을 보고 맞힐까? 현재 시간(hour)과 한 시간 전 기상 정보 8개를 쓴다.
#    id는 제출할 행을 찾는 번호로 보관한다. count는 정답이므로 입력에서 뺀다.
# 3. 무엇부터 확인할까? 세 파일의 크기와 열 이름, id 중복, 빈칸 수를 확인한다.
#    기상 정보가 같은 두 행도 서로 다른 관측일 수 있으니 바로 지우지 않는다.
# 4. 어떤 관계가 궁금한가? 시간대별 평균 대여량과 비가 올 때의 차이를 살핀다.
#    시간별 표본 수도 같이 본다. 관측 수가 적은 평균은 크게 흔들릴 수 있다.
# 5. 빈칸은 어떻게 채울까? 우선 연속값은 중앙값, 강수 여부는 최빈값을 쓴다.
#    결측이 많은 변수는 보관하고, 나중에 제외할 때 점수가 좋아지는지 비교한다.
# 6. 무엇을 바꿔 볼까? 같은 검증 구간에서 모델만 바꾼 뒤 시간 변수만 추가해 본다.
# 7. 무엇을 제출할까? test 715행의 예측값을 양식의 id에 맞춰 count에 넣는다.
#
# 다른 데이터에도 쓰는 기록 양식
# 예측 대상 ___ / 입력 후보 ___ / 제외할 열과 이유 ___ / 평가 기준 ___
# 관찰한 사실 ___ / 내 가설 ___ / 한 번에 바꿀 한 가지 ___ / 전후 점수 ___
#
# %% 1. 라이브러리와 파일 위치
from pathlib import Path  # 실행 위치와 상관없이 파일 경로를 다룬다.

import numpy as np  # 제곱근과 숫자 검사
import pandas as pd  # CSV, 표, 그룹별 통계
from sklearn.compose import ColumnTransformer  # 열 종류별로 처리 방법 지정
from sklearn.ensemble import RandomForestRegressor  # 여러 나무의 예측을 평균
from sklearn.impute import SimpleImputer  # 학습 데이터에서 결측치 대체값 계산
from sklearn.linear_model import LinearRegression  # 선형 관계를 기준으로 비교
from sklearn.metrics import mean_squared_error  # 예측 오차의 제곱 평균
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline  # 전처리와 모델을 묶어 검증마다 다시 학습
from sklearn.tree import DecisionTreeRegressor  # 조건을 나누며 대여량 예측

folder = Path(globals().get("__file__", "bike_study.py")).resolve().parent
if not (folder / "submission.csv").exists():
    folder = Path.cwd() / "ML_DAY_ALL/seoul/따릉이/bike"

# %% 2. 세 파일에서 빠진 열은 무엇일까?
train = pd.read_csv(folder / "train.csv")
test = pd.read_csv(folder / "test.csv")
submission = pd.read_csv(folder / "submission.csv")
for name, df in [("학습", train), ("예측", test), ("제출", submission)]:
    print(name, df.shape, "중복 id", df["id"].duplicated().sum())
    print(df.head(2))
print("학습에만 있는 열", train.columns.difference(test.columns).tolist())
assert train.shape == (1459, 11) and test.shape == (715, 10)
assert submission.shape == (715, 2) and submission["id"].equals(test["id"])
assert test["id"].is_unique and train["count"].notna().all()

# %% 3. 어떤 열부터 살펴봐야 할까?
# hour_bef_ 뒤 단어의 의미
# temperature 기온 / precipitation 강수 여부 / windspeed 풍속 / humidity 습도
# visibility 가시거리 / ozone 오존 / pm10 미세먼지 / pm2.5 초미세먼지
train.info()
print(train.describe().T)
missing = pd.DataFrame({
    "학습 빈칸": train.isna().sum(),
    "학습 비율(%)": train.isna().mean() * 100,
    "예측 빈칸": test.isna().sum(),
    "예측 비율(%)": test.isna().mean() * 100,
})
print(missing.round(2))
# 대조할 값은 초미세먼지 117/36개, 미세먼지 90/37개, 오존 76/35개다.
# test에는 count 열 자체가 없어서 위 표의 해당 칸이 NaN으로 표시된다.

# %% 4. 검증용 데이터를 따로 보관하고 학습 부분으로 가설 세우기
X = train.drop(columns=["id", "count"])
y = train["count"]
X_test = test[X.columns]
X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
study = X_tr.assign(count=y_tr)
rain = "hour_bef_precipitation"
hourly = study.groupby("hour")["count"].agg(["size", "mean", "median"])
print(hourly.round(1))
print(study.groupby(rain, dropna=False)["count"].agg(["size", "mean"]).round(1))
# 시간대별 평균이 가장 높은 시각은? 비가 오는 행이 충분히 많은가?
# 날짜가 없어 무작위 분할로 연습한다. 미래 기간에 대한 성능은 다를 수 있다.

# %% 5. 선택 실습. True로 바꾸면 시간별 변화와 기온별 분포를 볼 수 있다.
show_plots = False
if show_plots:
    import matplotlib.pyplot as plt  # 그래프 배치와 표시
    import seaborn as sns  # 산점도에서 강수 여부를 색으로 구분

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    hourly["mean"].plot(ax=axes[0], marker="o", ylabel="Mean rentals")
    sns.scatterplot(data=study, x="hour_bef_temperature", y="count", hue=rain, ax=axes[1])
    plt.tight_layout()
    plt.show()

# %% 6. 전처리와 학습을 왜 묶을까?
# 검증용 행이 중앙값과 최빈값 계산에 섞이지 않도록 매번 학습 부분에만 fit한다.
def build_model(features, model):
    numeric = features.columns.drop(rain)
    prep = ColumnTransformer([
        ("weather", SimpleImputer(strategy="median"), numeric),
        ("rain", SimpleImputer(strategy="most_frequent"), [rain]),
    ])
    return make_pipeline(prep, model)


# %% 7. 첫 기준 점수. 예측이 10대 빗나가면 제곱오차는 100이다.
baseline = build_model(X_tr, DecisionTreeRegressor(max_depth=5, random_state=42))
baseline.fit(X_tr, y_tr)
pred = baseline.predict(X_val)
print("검증 1회 RMSE", round(np.sqrt(mean_squared_error(y_val, pred)), 2))

# %% 8. 같은 5개 분할에서 모델과 파생변수 효과를 따로 비교하기
def add_rush_hour(df):
    result = df.copy()
    result["rush_hour"] = result["hour"].isin([7, 8, 9, 17, 18, 19]).astype(int)
    return result


forest = RandomForestRegressor(n_estimators=100, random_state=42)
experiments = [
    ("선형회귀", LinearRegression(), False),
    ("결정나무", DecisionTreeRegressor(max_depth=5, random_state=42), False),
    ("랜덤포레스트", forest, False),
    ("랜덤포레스트 + 출퇴근", forest, True),
]
folds = KFold(n_splits=5, shuffle=True, random_state=42)
scores = []
for name, model, use_rush in experiments:
    features = add_rush_hour(X_tr) if use_rush else X_tr
    # sklearn은 큰 점수를 선호하므로 음수로 돌려준 RMSE의 부호를 되돌린다.
    errors = -cross_val_score(build_model(features, model), features, y_tr,
                              cv=folds, scoring="neg_root_mean_squared_error")
    scores.append(errors.mean())
    print(name, errors.round(2), "평균 RMSE", round(errors.mean(), 2))
# 마지막 두 줄을 비교한다. 출퇴근 변수가 실제로 오차를 줄였을까?
# 복습용 대조표 (scikit-learn 1.9.1, 위 설정의 5회 평균, 제출 사이트 점수와 구분)
# 선형회귀 52.74 / 결정나무 47.68 / 랜덤포레스트 38.85 / 출퇴근 추가 38.94
# 출퇴근 추가 후 평균 오차가 0.09 늘었다. 이 실험에서는 개선 효과가 보이지 않는다.

# %% 9. 평균 오차가 가장 작은 설정을 고르고 전체 학습 자료로 다시 훈련하기
name, model, use_rush = experiments[np.argmin(scores)]
print("선택한 설정", name)
final_X = add_rush_hour(X) if use_rush else X
final_test = add_rush_hour(X_test) if use_rush else X_test
final_model = build_model(final_X, model)
final_model.fit(final_X, y)
answer = submission.copy()
answer["count"] = final_model.predict(final_test).clip(min=0)
assert np.isfinite(answer["count"]).all()
print(answer.shape, answer.head())
# 제출할 때만 아래 주석을 해제한다. 원본 양식과 다른 이름으로 저장한다.
# answer.to_csv(folder / "bike_predictions.csv", index=False)
