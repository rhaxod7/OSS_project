#데이터셋 로드
from sklearn.datasets import load_breast_cancer
data = load_breast_cancer()

X = data.data
y = data.target

#train / test split
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size = 0.2, random_state = 10)
