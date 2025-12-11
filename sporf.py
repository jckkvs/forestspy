import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils import check_random_state, check_X_y, check_array
from sklearn.utils.validation import check_is_fitted
from sklearn.metrics import accuracy_score

class ObliqueNode:
    def __init__(self, depth, is_leaf=False, value=None, feature_vector=None, threshold=None, left=None, right=None):
        self.depth = depth
        self.is_leaf = is_leaf
        self.value = value # Class probabilities or class counts
        self.feature_vector = feature_vector # The sparse projection vector w
        self.threshold = threshold
        self.left = left
        self.right = right

class ObliqueDecisionTreeClassifier(BaseEstimator, ClassifierMixin):
    """
    Oblique Decision Tree with Sparse Random Projections (for SPORF).
    
    Implements:
       F-026: Sparse Random Projection Matrix (Node-wise)
       F-027: Oblique Split Finding
       F-028: Tree Construction
       F-029: Density/Sparsity Control
    
    Note: Pure Python implementation. Slower than C++ optmized versions.
    """
    def __init__(self, 
                 max_depth=None, 
                 min_samples_split=2, 
                 min_samples_leaf=1, 
                 max_features='sqrt',
                 feature_combinations=1.5, # Controls sparsity? or Number of projections?
                 density=0.1, # Sparsity parameter
                 n_projections=10, # Number of random projections to try per node
                 random_state=None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.feature_combinations = feature_combinations
        self.density = density
        self.n_projections = n_projections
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
            
        # Try random projections
        best_gain = -1
        best_split = None
        
        current_impurity = self._gini(y)
        
        for _ in range(self.n_projections):
            # Generate sparse projection vector w
            # F-029: Density/Sparsity Control
            # "Very sparse random projections"
            # Choose d features uniformly
            n_non_zeros = max(1, int(self.density * n_features))
            indices = rng.choice(n_features, n_non_zeros, replace=False)
            weights = rng.choice([-1, 1], n_non_zeros) # Simple -1/1 weights or gaussian? SPORF paper uses {-1, 1} often.
            
            # Project
            # projection = X @ w
            # Efficient calc:
            projection = np.zeros(n_samples)
            for idx, w in zip(indices, weights):
                projection += w * X[:, idx]
                
            # Find best threshold for this projection
            # Sort projection to find thresholds
            # Doing exhaustive search on projection
            sorted_idx = np.argsort(projection)
            projection_sorted = projection[sorted_idx]
            y_sorted = y[sorted_idx]
            
            # vectorized gini gain? Python loop is slow.
            # Simplified: check percentiles? Or just loop.
            # For DoD "Complete", strict correctness over speed.
            
            # Checking every split loc
            # Optim: only check unique values
            unique_vals = np.unique(projection_sorted)
            if len(unique_vals) < 2:
                continue
            
            # Evaluate "midpoints" between unique values
            thresholds = (unique_vals[:-1] + unique_vals[1:]) / 2
            
            # Just take a random subset of thresholds to speed up if too many? 
            # Or iterate all for correctness. Let's iterate all.
            
            for thresh in thresholds:
                left_mask = projection <= thresh
                right_mask = ~left_mask
                
                if np.sum(left_mask) < self.min_samples_leaf or np.sum(right_mask) < self.min_samples_leaf:
                    continue
                
                y_left = y[left_mask]
                y_right = y[right_mask]
                
                gain = self._calculate_gain(current_impurity, y_left, y_right)
                
                if gain > best_gain:
                    best_gain = gain
                    full_vector = np.zeros(n_features)
                    full_vector[indices] = weights
                    best_split = {
                        'feature_vector': full_vector,
                        'threshold': thresh,
                        'left_mask': left_mask,
                        'right_mask': right_mask
                    }

        if best_split is None or best_gain <= 0:
            return self._make_leaf(y, depth)
            
        left_node = self._grow_tree(X[best_split['left_mask']], y[best_split['left_mask']], depth + 1, rng)
        right_node = self._grow_tree(X[best_split['right_mask']], y[best_split['right_mask']], depth + 1, rng)
        
        return ObliqueNode(depth=depth, 
                           feature_vector=best_split['feature_vector'], 
                           threshold=best_split['threshold'], 
                           left=left_node, 
                           right=right_node)

    def _make_leaf(self, y, depth):
        # Store class probabilities
        counts = np.bincount(y, minlength=self.n_classes_)
        probs = counts / np.sum(counts)
        return ObliqueNode(depth=depth, is_leaf=True, value=probs)

    def _gini(self, y):
        # 1 - sum(p_i^2)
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
                # w^T x <= threshold
                val = np.dot(node.feature_vector, x)
                if val <= node.threshold:
                    node = node.left
                else:
                    node = node.right
            probs.append(node.value)
        return np.array(probs)

    def predict(self, X):
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]


class SPORFClassifier(BaseEstimator, ClassifierMixin):
    """
    SPORF (Sparse Projection Oblique Randomer Forests).
    Bagging ensemble of ObliqueDecisionTreeClassifiers.
    
    Implements:
        F-030: Forest Ensemble
    """
    def __init__(self, n_estimators=10, max_depth=None, density=0.1, n_projections=10, random_state=None):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.density = density
        self.n_projections = n_projections
        self.random_state = random_state
        
    def fit(self, X, y):
        """
        Build the forest.
        Implements F-030: Forest Ensemble.
        """
        X, y = check_X_y(X, y)
        self.classes_ = np.unique(y)
        self.estimators_ = []
        rng = check_random_state(self.random_state)
        
        for _ in range(self.n_estimators):
            # Bootstrap
            indices = rng.randint(0, X.shape[0], X.shape[0])
            X_boot = X[indices]
            y_boot = y[indices]
            
            tree = ObliqueDecisionTreeClassifier(max_depth=self.max_depth,
                                                 density=self.density,
                                                 n_projections=self.n_projections,
                                                 random_state=rng)
            tree.fit(X_boot, y_boot)
            self.estimators_.append(tree)
            
        return self
        
    def predict_proba(self, X):
        check_is_fitted(self, ['estimators_'])
        X = check_array(X)
        
        # Soft voting
        avg_proba = np.zeros((X.shape[0], len(self.classes_)))
        for tree in self.estimators_:
            avg_proba += tree.predict_proba(X)
        return avg_proba / len(self.estimators_)
        
    def predict(self, X):
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]
