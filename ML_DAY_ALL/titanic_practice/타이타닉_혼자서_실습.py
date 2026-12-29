# %% 0. 오늘의 목표 — 승객 정보를 보고 생존 여부를 맞혀 보자
"""
VS Code에서 이 파일을 열고 오른쪽 위 ▶로 전체 실행하세요.
천천히 보려면 각 # %% 위의 Run Cell(셀 실행)을 위에서부터 눌러 보세요.
커널은 이 프로젝트의 .venv를 선택하세요. 셀을 건너뛰면 앞에서 만든 변수가 없어요.
새 환경이라면 터미널에서 python -m pip install pandas seaborn scikit-learn

오늘 풀 문제
  승객 한 명 = 표의 한 행
  나이, 성별, 객실 등급 등 = 예측에 쓸 단서 X (피처)
  survived = 맞혀야 할 정답 y (0 사망, 1 생존)
  가능한 답이 두 가지라서 '이진 분류'라고 해요.

1회차에는 코드를 바꾸지 말고 출력부터 읽으세요.
2회차에는 맨 아래 연습 문제를 하나씩 풀어 보세요.
캐글 파일 없이도 1~8단계를 모두 실행할 수 있어요.
"""
from pathlib import Path

import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text


# %% 1. 표에서 열 하나를 꺼내 보자
# = 오른쪽을 먼저 읽으세요. 타이타닉 표를 불러와서 df라는 이름을 붙입니다.
# 첫 다운로드 때는 인터넷이 필요해요. 이후에는 저장된 데이터를 사용해요.
df = sns.load_dataset("titanic")
print("\n1. 전체 표의 (행 수, 열 수)", df.shape)
print(df.head(3))  # 위에서 세 행만 보기
df.info()  # 각 열의 자료형과 값이 있는 행의 수

# df는 표를 가리키는 변수, 'fare'는 표에 적힌 열 이름이에요.
# []는 선택, ()는 실행. 왼쪽 변수 이름은 내가 정해요.
fare = df["fare"]
print("요금 열의 첫 세 값", fare.head(3).tolist())
print("요금 열의 자료형", type(fare))  # 한 열은 Series
print("처음 세 명의 단서와 정답")
print(df[["age", "sex", "fare", "survived"]].head(3))
# 대괄호가 두 겹인 이유는 안쪽에서 열 이름 목록을 만들고 바깥쪽에서 선택하기 때문이에요.


# %% 2. 문제와 정답을 분리하고 모의시험지를 만들자
# 먼저 생각해 보기. alive(살아 있는지)를 단서로 주면 어떻게 될까요?
# alive는 survived를 yes/no로 바꾼 열이에요. 정답을 미리 알려 주는 '데이터 누수'입니다.
features = ["pclass", "sex", "age", "fare", "sibsp", "parch"]
# pclass는 객실 등급, sibsp는 동승한 형제자매와 배우자 수, parch는 부모와 자녀 수
X = df[features]
y = df["survived"]

# 승객을 공부용 80%, 채점용 20%로 나눠요. 같은 승객의 X와 y는 한 쌍으로 이동해요.
# random_state를 고정하면 재실행해도 같은 사람으로 시험을 봐요.
# stratify=y는 두 그룹의 생존자 비율을 비슷하게 유지해요.
X_train, X_valid, y_train, y_valid = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print("\n2. 공부할 승객 수", len(X_train), "/ 채점할 승객 수", len(X_valid))
print("첫 번째 공부용 승객의 단서\n", X_train.iloc[0])
print("이 승객의 정답", y_train.iloc[0])  # iloc[0]은 현재 표의 첫 번째 위치


# %% 3. 빈칸과 유난히 큰 값을 살펴보자
print("\n3. 열별 빈칸 수\n", X_train.isnull().sum())
print("전체 빈칸 수", X_train.isnull().sum().sum())
print("빈칸이 있는 행을 모두 지우면 남는 인원", len(X_train.dropna()))
# dropna()의 결과를 저장하지 않았으니 X_train은 그대로예요.
# 모델에 넣는 열을 바꿔도 관찰할 수 있도록 원본에서 공부용 승객만 골라요.
study = df.loc[X_train.index, ["sex", "pclass", "fare"]]
print("요금 분포\n", study["fare"].describe())
print("요금이 가장 비싼 세 명\n", study.nlargest(3, "fare"))
# 비싼 객실의 실제 요금일 수 있으니 큰 값이라고 바로 지우지 않아요.

# 0과 1의 평균이 왜 생존율일까요? 세 명의 정답이 [1, 0, 1]이면 평균은 2/3이에요.
print("공부용 승객의 성별 생존율\n", y_train.groupby(study["sex"]).mean())
print("공부용 승객의 객실 등급별 생존율\n", y_train.groupby(study["pclass"]).mean())
# 이 표는 관찰된 차이를 보여 줘요. 차이가 생긴 원인까지 증명하지는 않아요.


# %% 4. 컴퓨터가 사용할 숫자 표를 만들자
# def는 여러 번 쓸 작업에 이름을 붙이는 문법이에요. 호출할 때 함수 안의 코드가 실행돼요.
# train은 기준을 구할 공부용 표, other는 같은 기준을 적용할 새로운 표예요.
def prepare(train, other):
    train = train.copy()  # 원본을 보존해요.
    other = other.copy()
    for column in train.columns:  # 열 이름을 하나씩 column에 넣어요.
        if column == "sex":
            # mode()는 가장 자주 나온 값들의 목록 형태예요. 그중 첫 값을 꺼내요.
            fill_value = train[column].mode().iloc[0]
        else:
            # 중앙값은 값을 순서대로 세웠을 때 가운데 값이에요.
            fill_value = train[column].median()

        # 시험지에서 기준을 새로 계산하면 시험 정보를 미리 쓰게 돼요.
        for table in [train, other]:
            table[column] = table[column].fillna(fill_value)
            if column == "sex":
                # 문자에 숫자 이름표를 붙이는 인코딩이에요. 숫자에 우열은 없어요.
                table[column] = table[column].map({"female": 0, "male": 1})
    return train, other  # 바꾼 표 두 개를 돌려줘요.


train_ready, valid_ready = prepare(X_train, X_valid)
print("\n4. 변환 전\n", X_train.head(3))
print("변환 후\n", train_ready.head(3))
print("변환 후 공부용 빈칸 수", train_ready.isna().sum().sum())
if "age" in features:
    missing_age = X_train["age"].isna()
    print("나이가 비어 있던 승객에게 채운 값", train_ready.loc[missing_age, "age"].head(3).tolist())


# %% 5. fit이 실제로 무엇을 했는지 눈으로 확인하자
# 결정 트리는 '객실 등급이 2.5 이하인가?' 같은 질문을 차례로 던져요.
# 예를 들어 등급이 1, 2, 3이라면 2.5 이하는 1등급과 2등급을 묶은 거예요.
# 값의 크기 순서로 나누므로 이번 모델에는 별도 스케일링이 필요 없어요.
depth = 3  # 한 승객에게 최대 몇 단계까지 질문할지 정해요.
model = DecisionTreeClassifier(max_depth=depth, random_state=42)

# 위 줄까지는 모델을 만들기만 했어요. 이제 문제와 정답을 같이 보여 줍니다.
model.fit(train_ready, y_train)
# fit이 끝나면 어떤 열을 어떤 숫자로 나눌지 모델 안에 저장돼요.
print("\n5. 모델이 찾아낸 질문들")
print(export_text(model, feature_names=list(train_ready.columns)))
# 들여쓰기를 따라 한 갈래씩 읽으세요. class: 0은 사망 예측, class: 1은 생존 예측이에요.


# %% 6. 정답을 가리고 한 사람부터 예측해 보자
one = valid_ready.iloc[[0]]  # [[0]]으로 한 행을 골라도 표 형태를 유지해요.
print("\n6. 모의시험 첫 승객\n", one)
print("모델의 예상 답", model.predict(one)[0])
print("실제 정답", y_valid.iloc[0])

# predict에는 문제만 넣어요. 앞에서 배운 질문을 그대로 적용해요.
predictions = model.predict(valid_ready)
result = X_valid.copy()
result["예측"] = predictions
result["정답"] = y_valid
result["맞혔나"] = result["예측"] == result["정답"]  # ==는 양쪽 값이 같은지 비교해요.
print(result.head(8))


# %% 7. 몇 명을 맞혔을까? 모델 없이 찍었을 때와 비교하자
correct = result["맞혔나"].sum()  # True는 1, False는 0으로 합산돼요.
accuracy = correct / len(result)
common_answer = y_train.mode().iloc[0]
baseline = (y_valid == common_answer).mean()
print(f"\n7. 모두 {common_answer}번으로 찍으면 {baseline:.1%}")
print(f"모델은 {len(result)}명 중 {correct}명 정답, 정확도 {accuracy:.1%}")
print(f"공부했던 사람을 다시 맞히면 {model.score(train_ready, y_train):.1%}")
print("틀린 사례 세 개\n", result[result["맞혔나"] == False].head(3))
# 공부용 점수만 높고 새 승객 점수가 낮다면 과적합을 의심할 수 있어요.


# %% 8. 직접 해 보기 — 한 번에 한 가지만 바꾸고 전체를 다시 실행하세요.
# ① 2단계의 features를 ["sex"]로 바꿔 보세요. 점수가 어떻게 달라졌나요?
# ② features를 원래대로 돌리고 5단계의 depth를 1, 3, 15로 바꿔 보세요.
#    공부용 점수와 모의시험 점수를 각각 적고 비교하세요. 깊을수록 항상 좋을까요?
# ③ 아래 두 승객은 객실 등급만 달라요. 5단계의 질문을 따라 먼저 손으로 예측해 보세요.
guests = pd.DataFrame({
    "pclass": [1, 3], "sex": ["female", "female"], "age": [28, 28],
    "fare": [30, 30], "sibsp": [0, 0], "parch": [0, 0]
})
_, guests_ready = prepare(X_train, guests[features])
print("\n8. 가상 승객 두 명의 예측", model.predict(guests_ready))
# 두 결과가 같아도 괜찮아요. 해당 갈래에서 등급이 답을 바꾸는지 확인하세요.
# 복습 질문. 왜 fit에는 y_train이 있고 predict에는 y_valid가 없을까요?
# 답. 공부할 때는 정답을 보고 규칙을 찾고, 시험에서는 그 규칙으로 답을 만들어야 해요.


# %% 9. 선택 실습 — 실제 캐글 제출 파일 만들기
# https://www.kaggle.com/competitions/titanic/data 에서 받은 압축을 풀고
# 이 파일 옆에 titanic 폴더를 만들어 train.csv와 test.csv를 넣으세요.
# 실습/타이타닉_혼자서_실습.py 와 실습/titanic/train.csv 형태예요.
# 아래 False를 True로 바꾸고 파일 전체를 실행하세요. 사이트에 자동 제출되지는 않아요.
make_submission = False
if make_submission:
    folder = Path(__file__).resolve().parent / "titanic" if "__file__" in globals() else Path.cwd() / "titanic"
    if not folder.exists() and (Path.cwd() / "실습" / "titanic").exists():
        folder = Path.cwd() / "실습" / "titanic"
    if not all((folder / name).is_file() for name in ["train.csv", "test.csv"]):
        raise FileNotFoundError(f"{folder} 안에 캐글 train.csv와 test.csv를 넣어 주세요.")
    train = pd.read_csv(folder / "train.csv")
    test = pd.read_csv(folder / "test.csv")
    # 캐글은 Age, Fare처럼 대문자로 시작해요. 위에서 쓴 소문자 이름으로 통일해요.
    train.columns = train.columns.str.lower()
    test.columns = test.columns.str.lower()
    full_ready, test_ready = prepare(train[features], test[features])
    final_model = DecisionTreeClassifier(max_depth=depth, random_state=42)
    final_model.fit(full_ready, train["survived"])  # 이제 정답이 있는 승객 전원으로 공부해요.
    submission = pd.DataFrame({
        "PassengerId": test["passengerid"],
        "Survived": final_model.predict(test_ready)
    })
    assert len(submission) == 418 and submission["PassengerId"].is_unique
    assert submission["Survived"].isin([0, 1]).all()
    output = folder / "submission.csv"
    submission.to_csv(output, index=False)  # 불필요한 행 번호는 저장하지 않아요.
    print("캐글에 직접 올릴 파일", output)
    print(submission.head())
