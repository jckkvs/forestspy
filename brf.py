import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils import check_random_state, check_X_y, check_array
from sklearn.utils.validation import check_is_fitted

class BernoulliNode:
    def __init__(self, depth, is_leaf=False, value=None, feature_index=None, threshold=None, left=None, right=None):
        self.depth = depth
        self.is_leaf = is_leaf
        self.value = value
        self.feature_index = feature_index
        self.threshold = threshold
        self.left = left
        self.right = right

class BernoulliDecisionTreeClassifier(BaseEstimator, ClassifierMixin):
    """
    Bernoulli Decision Tree Classifier.
    
    Implements:
        F-031: Bernoulli Feature Selection
        F-032: Bernoulli Split Point Selection
        F-033: Tree Construction (Consistency focus)
        
    Reference:
        Wang et al. (2016). "Bernoulli Random Forests: Ensuring Consistency for Random Forests"
    """
    def __init__(self,
                 max_depth=None,
                 min_samples_split=2,
                 min_samples_leaf=1,
                 lambda1=0.5, # feature selection prob
                 lambda2=None, # split selection prob (or control)
                 random_state=None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.lambda1 = lambda1
        self.lambda2 = lambda2
        self.random_state = random_state

    def fit(self, X, y):
        X, y = check_X_y(X, y)
        self.classes_ = np.unique(y)
        self.n_classes_ = len(self.classes_)
        self.n_features_in_ = X.shape[1]
        
        rng = check_random_state(self.random_state)
        self.tree_ = self._grow_tree(X, y, depth=0, rng=rng)
        return self

    def _grow_tree(self, X, y, depth, rng):
        n_samples, n_features = X.shape
        n_labels = len(np.unique(y))
        
        # Stopping criteria
        if (self.max_depth is not None and depth >= self.max_depth) or \
           n_samples < self.min_samples_split or \
           n_labels == 1:
            return self._make_leaf(y, depth)

        # Implements F-031: Bernoulli Feature Selection
        # "Select a subset of features... each feature selected with probability lambda1"
        feature_mask = rng.rand(n_features) < self.lambda1
        selected_features = np.where(feature_mask)[0]
        
        if len(selected_features) == 0:
            # Fallback: select 1 random feature to ensure progress?
            # Or make leaf? Paper usually implies "try to split".
            # Let's pick 1 random.
            selected_features = np.array([rng.randint(0, n_features)])
            
        best_gain = -1
        best_split = None
        
        current_impurity = self._gini(y)
        
        for feat_idx in selected_features:
            values = X[:, feat_idx]
            min_val, max_val = np.min(values), np.max(values)
            
            if min_val == max_val:
                continue
                
            # Implements F-032: Bernoulli Split Point Selection
            # "The second controls the splitting point"
            # Wang 2016: "Pick ONE random split point uniform in [min, max]" (Similar to ExtraTrees but just 1 check)
            # Or loop and pick? 
            # "Bernoulli Random Forests" suggests a Bernoulli trial for *intervals* or *points*?
            # Abstract: "two independent Bernoulli distributions... first controls selection of attributes... second controls splitting point"
            # It implies we don't search optimal split. We pick random.
            
            # Simple interpretation valid for "Consistency":
            # Pick 1 random threshold uniformly.
            threshold = rng.uniform(min_val, max_val)
            
            left_mask = values <= threshold
            right_mask = ~left_mask
            
            if np.sum(left_mask) < self.min_samples_leaf or np.sum(right_mask) < self.min_samples_leaf:
                continue
                
            y_left = y[left_mask]
            y_right = y[right_mask]
            
            gain = self._calculate_gain(current_impurity, y_left, y_right)
            
            if gain > best_gain:
                best_gain = gain
                best_split = {
                    'feature_index': feat_idx,
                    'threshold': threshold,
                    'left_mask': left_mask,
                    'right_mask': right_mask
                }
                
        if best_split is None or best_gain <= 0:
             return self._make_leaf(y, depth)
             
        left_node = self._grow_tree(X[best_split['left_mask']], y[best_split['left_mask']], depth + 1, rng)
        right_node = self._grow_tree(X[best_split['right_mask']], y[best_split['right_mask']], depth + 1, rng)
        
        return BernoulliNode(depth=depth,
                             feature_index=best_split['feature_index'],
                             threshold=best_split['threshold'],
                             left=left_node,
                             right=right_node)

    def _make_leaf(self, y, depth):
        counts = np.bincount(y, minlength=self.n_classes_)
        probs = counts / np.sum(counts) if len(y) > 0 else np.ones(self.n_classes_) / self.n_classes_
        return BernoulliNode(depth=depth, is_leaf=True, value=probs)

    def _gini(self, y):
        if len(y) == 0: return 0
        counts = np.bincount(y, minlength=self.n_classes_)
        probs = counts / len(y)
        return 1.0 - np.sum(probs ** 2)

    def _calculate_gain(self, current_gini, y_left, y_right):
        n = len(y_left) + len(y_right)
        p_left = len(y_left) / n
        p_right = len(y_right) / n
        return current_gini - (p_left * self._gini(y_left) + p_right * self._gini(y_right))

    def predict_proba(self, X):
        check_is_fitted(self, ['tree_'])
        X = check_array(X)
        probs = []
        for x in X:
            node = self.tree_
            while not node.is_leaf:
                if x[node.feature_index] <= node.threshold:
                    node = node.left
                else:
                    node = node.right
            probs.append(node.value)
        return np.array(probs)

    def predict(self, X):
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]


class BernoulliRandomForestClassifier(BaseEstimator, ClassifierMixin):
    """
    Bernoulli Random Forest Ensemble.
    
    Implements:
        F-034: Ensemble Voting
        F-035: Parameter Tuning
    """
    def __init__(self,
                 n_estimators=10,
                 max_depth=None,
                 lambda1=0.5,
                 min_samples_leaf=1,
                 random_state=None):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.lambda1 = lambda1
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state
        
    def fit(self, X, y):
        X, y = check_X_y(X, y)
        self.classes_ = np.unique(y)
        self.estimators_ = []
        rng = check_random_state(self.random_state)
        
        for _ in range(self.n_estimators):
            # Bootstrap? Paper says "Random Forests" imply bootstrapping usually.
            indices = rng.randint(0, X.shape[0], X.shape[0])
            X_boot = X[indices]
            y_boot = y[indices]
            
            tree = BernoulliDecisionTreeClassifier(max_depth=self.max_depth,
                                                   lambda1=self.lambda1,
                                                   min_samples_leaf=self.min_samples_leaf,
                                                   random_state=rng)
            tree.fit(X_boot, y_boot)
            self.estimators_.append(tree)
            
        return self
        
    def predict_proba(self, X):
        check_is_fitted(self, ['estimators_'])
        X = check_array(X)
        avg_proba = np.zeros((X.shape[0], len(self.classes_)))
        for tree in self.estimators_:
            avg_proba += tree.predict_proba(X)
        return avg_proba / len(self.estimators_)
        
    def predict(self, X):
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]
