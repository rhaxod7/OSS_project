#데이터셋 로드
from sklearn.datasets import load_breast_cancer
data = load_breast_cancer()

X = data.data
y = data.target

#train / test split
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size = 0.2, random_state = 10)

#모델 학습
from sklearn.ensemble import RandomForestClassifier #from sklearn.tree import DecisionTreeClassifier
model = RandomForestClassifier(random_state=10) #model = DecisionTreeClassifier(random_state=10)

model.fit(X_train, y_train)

#예측 및 정확도
y_pred = model.predict(X_test)

from sklearn.metrics import accuracy_score
accuracy = accuracy_score(y_test, y_pred)

print(accuracy)
