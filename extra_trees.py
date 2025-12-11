import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils import check_random_state, check_X_y, check_array
from sklearn.utils.validation import check_is_fitted

class ExtraTreeNode:
    def __init__(self, depth, is_leaf=False, value=None, feature_index=None, threshold=None, left=None, right=None):
        self.depth = depth
        self.is_leaf = is_leaf
        self.value = value
        self.feature_index = feature_index
        self.threshold = threshold
        self.left = left
        self.right = right

class ExtraTreeDecisionClassifier(BaseEstimator, ClassifierMixin):
    """
    Extremely Randomized Tree Classifier (Single Tree).
    
    Implements:
        F-036: Random Feature Subset Selection
        F-037: Random Split Point Generation (Uniform)
        F-038: Split Evaluation
        F-039: Tree Construction
    
    Reference:
        Geurts, P., Ernst, D., & Wehenkel, L. (2006). Extremely randomized trees.
        Machine learning, 63(1), 3-42.
    """
    def __init__(self,
                 max_depth=None,
                 min_samples_split=2,
                 min_samples_leaf=1,
                 max_features='sqrt',
                 random_state=None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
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

        # Implements F-036: Random Feature Subset Selection
        # Determine number of features to check
        if isinstance(self.max_features, str):
            if self.max_features == 'sqrt':
                n_feats_to_select = max(1, int(np.sqrt(n_features)))
            elif self.max_features == 'log2':
                n_feats_to_select = max(1, int(np.log2(n_features)))
            else:
                n_feats_to_select = n_features
        elif isinstance(self.max_features, int):
            n_feats_to_select = min(self.max_features, n_features)
        elif isinstance(self.max_features, float):
            n_feats_to_select = max(1, int(self.max_features * n_features))
        else:
            n_feats_to_select = n_features # Default to all? Or error? None -> all usually.

        # Select features without replacement
        selected_features = rng.choice(n_features, n_feats_to_select, replace=False)
        
        best_gain = -1
        best_split = None
        
        current_impurity = self._gini(y)
        
        for feat_idx in selected_features:
            values = X[:, feat_idx]
            min_val, max_val = np.min(values), np.max(values)
            
            if min_val == max_val:
                continue
                
            # Implements F-037: Random Split Point Generation (Uniform)
            # "Selects a split point at random, uniformly in [amin, amax]"
            threshold = rng.uniform(min_val, max_val)
            
            left_mask = values <= threshold
            right_mask = ~left_mask
            
            if np.sum(left_mask) < self.min_samples_leaf or np.sum(right_mask) < self.min_samples_leaf:
                continue
                
            y_left = y[left_mask]
            y_right = y[right_mask]
            
            # Implements F-038: Split Evaluation
            gain = self._calculate_gain(current_impurity, y_left, y_right)
            
            if gain > best_gain:
                best_gain = gain
                best_split = {
                    'feature_index': feat_idx,
                    'threshold': threshold,
                    'left_mask': left_mask,
                    'right_mask': right_mask
                }
                
        if best_split is None or best_gain < 0:
             return self._make_leaf(y, depth)
             
        # Implements F-039: Tree Construction
        left_node = self._grow_tree(X[best_split['left_mask']], y[best_split['left_mask']], depth + 1, rng)
        right_node = self._grow_tree(X[best_split['right_mask']], y[best_split['right_mask']], depth + 1, rng)
        
        return ExtraTreeNode(depth=depth,
                             feature_index=best_split['feature_index'],
                             threshold=best_split['threshold'],
                             left=left_node,
                             right=right_node)

    def _make_leaf(self, y, depth):
        y = y.astype(int)
        counts = np.bincount(y, minlength=self.n_classes_)
        probs = counts / np.sum(counts) if len(y) > 0 else np.ones(self.n_classes_) / self.n_classes_
        return ExtraTreeNode(depth=depth, is_leaf=True, value=probs)

    def _gini(self, y):
        if len(y) == 0: return 0
        y = y.astype(int)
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


class ExtraTreesClassifier(BaseEstimator, ClassifierMixin):
    """
    Extremely Randomized Trees Ensemble.
    
    Implements:
        F-040: Forest Ensemble
    """
    def __init__(self,
                 n_estimators=100,
                 max_depth=None,
                 min_samples_split=2,
                 min_samples_leaf=1,
                 max_features='sqrt',
                 bootstrap=False, # Standard ExtraTrees defaults to False
                 random_state=None):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.random_state = random_state
        
    def fit(self, X, y):
        X, y = check_X_y(X, y)
        self.classes_ = np.unique(y)
        self.estimators_ = []
        rng = check_random_state(self.random_state)
        
        for _ in range(self.n_estimators):
            if self.bootstrap:
                indices = rng.randint(0, X.shape[0], X.shape[0])
                X_subset = X[indices]
                y_subset = y[indices]
            else:
                # Use entire dataset
                X_subset = X
                y_subset = y
            
            tree = ExtraTreeDecisionClassifier(max_depth=self.max_depth,
                                               min_samples_split=self.min_samples_split,
                                               min_samples_leaf=self.min_samples_leaf,
                                               max_features=self.max_features,
                                               random_state=rng)
            tree.fit(X_subset, y_subset)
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
