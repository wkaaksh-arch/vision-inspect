"""동전을 두 번 던지면 앞면이 정확히 한 번 나올 확률은 얼마일까?

위에서부터 읽으며 print가 무엇을 출력할지 먼저 예상해 보세요.
VS Code에서 전체 파일을 실행하거나 # %% 단위로 위에서부터 실행할 수 있어요.

H는 앞면, T는 뒷면입니다. 매번 앞면과 뒷면이 나올 확률은 각각 1/2이고
첫 번째 결과가 두 번째 결과에 영향을 주지 않는다고 가정합니다.
그래서 HH, HT, TH, TT 네 결과의 확률은 각각 1/4로 같아요.
"""

# %% 1. 가능한 결과를 빠짐없이 나열하기
from itertools import product
from collections import Counter
from fractions import Fraction

# product("HT", repeat=2)는 product("HT", "HT")와 같아요.
# 첫 번째 자리와 두 번째 자리에 각각 H 또는 T를 넣습니다.
# list()로 결과를 모으면 나중에 다시 읽거나 개수를 셀 수 있어요.
omega = list(product("HT", repeat=2))
total = len(omega)

# 가능한 결과 전체를 표본공간(Ω), 개별 결과 하나를 근원사건이라고 해요.
print("1. 가능한 결과", omega)
print("전체 경우의 수", total)

# %% 2. 각 결과를 숫자로 바꾸기
# 확률변수는 실험 결과에 숫자를 붙이는 규칙이에요.
# 여기서는 앞면의 개수를 세는 규칙을 사용해요.
# X는 그 규칙을 각 결과에 적용해서 얻은 숫자들을 담는 리스트입니다.
X = []
print("\n2. 결과별 앞면 개수")
for w in omega:
    # w에는 한 번에 결과 하나가 들어와요. 예를 들어 ('H', 'T')예요.
    heads = w.count("H")
    X.append(heads)  # 리스트 맨 뒤에 숫자 하나 추가
    print(w, "→ 앞면", heads, "개 → 지금까지의 X", X)

# 위 반복문을 한 줄로 줄인 강의 코드입니다. 이런 문법을 리스트 컴프리헨션이라고 해요.
# X = [w.count("H") for w in omega]
# 읽는 순서가 헷갈리면 'omega에서 w를 하나씩 꺼내 H를 센다'라고 읽어 보세요.

# %% 3. 같은 숫자가 몇 번 등장했는지 세기
# w.count("H")는 결과 하나 안에서 H를 세고,
# Counter(X)는 리스트 전체에서 0, 1, 2가 각각 몇 번 등장했는지 세요.
counts = Counter(X)
print("\n3. 숫자별 등장 횟수", counts)

# .items()는 (키, 값) 쌍을 꺼내고 sorted()는 앞 숫자부터 비교해 정렬해요.
pairs = sorted(counts.items())
print("정렬한 (앞면 개수, 경우의 수)", pairs)
# [(0, 1), (1, 2), (2, 1)]에서 가운데 (1, 2)를 읽어 볼까요?
# 앞면이 1개인 결과가 2가지라는 뜻이에요. HT와 TH가 여기에 해당해요.

# %% 4. 경우의 수를 확률로 바꾸기
# 모든 결과의 가능성이 같으므로 다음처럼 계산할 수 있어요.
#
#           원하는 경우의 수 (분자 c)       2
# 확률 =  --------------------------  =  ---  =  1/2   (앞면이 1개일 때)
#            전체 경우의 수 (분모 total)    4
#
# 확률질량함수(PMF)는 각 숫자에 해당하는 확률을 알려 줘요.
# 파이썬에서는 딕셔너리에 {앞면 개수: 확률} 형태로 저장해 볼게요.
pmf = {}
print("\n4. 분자와 분모 확인하기")
for x, c in pairs:
    # (1, 2)를 꺼내면 x에 1, c에 2가 들어갑니다.
    p = Fraction(c, total)  # Fraction(2, 4)는 자동으로 1/2로 약분돼요.
    pmf[x] = p             # x를 키로 삼아 확률 p를 저장해요.
    print(f"앞면 {x}개 → 전체 {total}가지 중 {c}가지 → {c}/{total} = {p}")

# %% 5. 확률표 읽기
print("\n5. 앞면 개수별 확률")
for x, p in pmf.items():
    # f 문자열 안의 {x}와 {p} 자리에는 각 변수의 값이 들어가요.
    print(f"P(X = {x}) = {p}")

print("앞면이 정확히 한 번 나올 확률", pmf[1])
print("모든 확률의 합", sum(pmf.values()))  # 가능한 결과를 모두 합치면 1

# %% 6. 강의의 한 줄 코드와 비교하기
# 오른쪽의 for부터 읽어 보세요. (x, c)를 하나씩 꺼낸 뒤
# x를 키로, Fraction(c, len(omega))를 값으로 딕셔너리에 넣습니다.
short_pmf = {x: Fraction(c, len(omega)) for x, c in sorted(Counter(X).items())}

# = 는 값을 저장하고 == 는 두 값이 같은지 비교해요.
# 딕셔너리의 : 은 키와 값을 구분하고, for문 끝의 : 은 반복할 코드의 시작을 알려줘요.
print("\n6. 한 줄 코드와 풀어 쓴 코드의 결과가 같은가요?", short_pmf == pmf)

# 연습 문제
# 1단계의 repeat=2를 repeat=3으로 바꾸고 파일을 처음부터 다시 실행해 보세요.
# 앞면이 한 번인 결과를 직접 적어 본 후 pmf[1]과 비교해 보세요.
# 정답은 HTT, THT, TTH로 전체 8가지 중 3가지이므로 3/8이에요.
