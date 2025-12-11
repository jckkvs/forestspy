import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, ClassifierMixin
from ..core.tree import DecisionTreeRegressor
from scipy.special import expit

class GradientBoostingRegressor(BaseEstimator, RegressorMixin):
    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=3, min_samples_split=2, min_samples_leaf=1, max_features=None):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.estimators_ = []
        self.initial_prediction_ = 0.0

    def fit(self, X, y):
        self.estimators_ = []
        self.initial_prediction_ = np.mean(y)
        current_pred = np.full(y.shape, self.initial_prediction_)
        
        for i in range(self.n_estimators):
            # Compute residuals (negative gradient for MSE)
            residuals = y - current_pred
            
            # Fit tree to residuals
            tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features
            )
            tree.fit(X, residuals)
            self.estimators_.append(tree)
            
            # Update predictions
            update = tree.predict(X)
            current_pred += self.learning_rate * update
            
        return self

    def predict(self, X):
        pred = np.full(X.shape[0], self.initial_prediction_)
        for tree in self.estimators_:
            pred += self.learning_rate * tree.predict(X)
        return pred

class GradientBoostingClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=3, min_samples_split=2, min_samples_leaf=1, max_features=None):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.estimators_ = []
        self.initial_prediction_ = 0.0 # Log-odds

    def fit(self, X, y):
        # Binary classification only for MVP
        self.estimators_ = []
        # Initial log-odds
        pos_frac = np.mean(y)
        self.initial_prediction_ = np.log(pos_frac / (1 - pos_frac))
        
        current_log_odds = np.full(y.shape, self.initial_prediction_)
        
        for i in range(self.n_estimators):
            # Probabilities
            p = expit(current_log_odds)
            
            # Residuals (gradients for Log Loss)
            residuals = y - p
            
            # Fit tree to residuals
            tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features
            )
            tree.fit(X, residuals)
            
            # For classification, leaves should ideally be optimized for log-loss (Newton step)
            # But standard GBM often just fits residuals. 
            # We stick to simple residual fitting for "God Forest" MVP.
            self.estimators_.append(tree)
            
            update = tree.predict(X)
            current_log_odds += self.learning_rate * update
            
        return self

    def predict_proba(self, X):
        log_odds = np.full(X.shape[0], self.initial_prediction_)
        for tree in self.estimators_:
            log_odds += self.learning_rate * tree.predict(X)
        
        p = expit(log_odds)
        return np.vstack([1-p, p]).T

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] > 0.5).astype(int)
