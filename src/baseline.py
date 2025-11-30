from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import roc_auc_score

def train_logistic(X_train, y_train, X_test, y_test):
    model = LogisticRegression(max_iter=200)
    model.fit(X_train, y_train)
    auc = roc_auc_score(y_test, model.predict_proba(X_test)[:,1])
    return model, auc

def train_tree(X_train, y_train, X_test, y_test):
    model = DecisionTreeClassifier(max_depth=5)
    model.fit(X_train, y_train)
    auc = roc_auc_score(y_test, model.predict_proba(X_test)[:,1])
    return model, auc
