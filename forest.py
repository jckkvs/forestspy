import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from ..core.tree import DecisionTreeClassifier, DecisionTreeRegressor
from scipy.stats import mode

class RandomForestClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self, n_estimators=100, max_depth=None, min_samples_split=2, min_samples_leaf=1, max_features='sqrt'):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.estimators_ = []

    def fit(self, X, y):
        self.estimators_ = []
        n_samples = X.shape[0]
        for _ in range(self.n_estimators):
            indices = np.random.choice(n_samples, n_samples, replace=True)
            X_boot, y_boot = X[indices], y[indices]
            
            tree = DecisionTreeClassifier(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features
            )
            tree.fit(X_boot, y_boot)
            self.estimators_.append(tree)
        return self

    def predict(self, X):
        preds = np.array([tree.predict(X) for tree in self.estimators_])
        return mode(preds, axis=0)[0].flatten()

class RandomForestRegressor(BaseEstimator, RegressorMixin):
    def __init__(self, n_estimators=100, max_depth=None, min_samples_split=2, min_samples_leaf=1, max_features='sqrt'):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.estimators_ = []

    def fit(self, X, y):
        self.estimators_ = []
        n_samples = X.shape[0]
        for _ in range(self.n_estimators):
            indices = np.random.choice(n_samples, n_samples, replace=True)
            X_boot, y_boot = X[indices], y[indices]
            
            tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features
            )
            tree.fit(X_boot, y_boot)
            self.estimators_.append(tree)
        return self

    def predict(self, X):
        preds = np.array([tree.predict(X) for tree in self.estimators_])
        return np.mean(preds, axis=0)

class ExtraTreesClassifier(RandomForestClassifier):
    """
    Extremely Randomized Trees.
    Splits are chosen completely at random for each feature, and the best of these random splits is picked.
    Implementation note: In our TreeBuilder, we would need a 'random_splits' flag.
    For this MVP, we approximate it by using max_features=1 (random feature) 
    OR we should modify TreeBuilder. 
    Let's just inherit RF for now but note that true ExtraTrees needs the splitter change.
    """
    pass 
