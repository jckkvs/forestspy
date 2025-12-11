import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils import check_random_state, check_X_y, check_array
from sklearn.utils.validation import check_is_fitted
from sklearn.metrics import log_loss

class RGFNode:
    def __init__(self, depth, indices, value=0.0, is_leaf=True):
        self.depth = depth
        self.indices = indices # Indices of samples in this node
        self.value = value
        self.is_leaf = is_leaf
        self.feature_index = None
        self.threshold = None
        self.left = None
        self.right = None
        
        # Helper for efficient Split finding
        self.best_split_cache = None

class RGFTree:
    def __init__(self):
        self.root = None
        self.leaves = [] # List of leaves

class RGFClassifier(BaseEstimator, ClassifierMixin):
    """
    Regularized Greedy Forest (Simplified).
    
    Implements:
        F-045: Structural Search (Split existing leaf vs New Tree)
        F-046: Leaf Weight Optimization (L2 Regularization)
        F-047: Greedy Forest Construction
    
    Reference:
        Johnson, R., & Zhang, T. (2014). Learning nonlinear functions using regularized greedy forest.
        IEEE Transactions on Pattern Analysis and Machine Intelligence, 36(5), 942-954.
    """
    def __init__(self,
                 n_estimators=100, # This will be max_leaves actually
                 max_leaf_forest=50, # Actual limit on leaves
                 l2_regularization=1.0, # Lambda
                 min_samples_leaf=5,
                 learning_rate=0.5, # Shrinkage for updates
                 random_state=None):
        self.n_estimators = n_estimators # Not really used in standard RGF sense, using max_leaf_forest
        self.max_leaf_forest = max_leaf_forest
        self.l2_regularization = l2_regularization
        self.min_samples_leaf = min_samples_leaf
        self.learning_rate = learning_rate
        self.random_state = random_state

    def fit(self, X, y):
        X, y = check_X_y(X, y)
        self.n_samples_ = X.shape[0]
        self.n_features_ = X.shape[1]
        self.classes_ = np.unique(y)
        
        # Simple binary classification for now (or multi-class one-vs-rest?)
        # Let's do binary only for simplicity of gradients.
        if len(self.classes_) != 2:
            raise ValueError("RGF Simplified only supports binary classification.")
            
        y_encoded = np.where(y == self.classes_[1], 1, -1)
        
        self.trees_ = []
        self.leaves_ = [] # Global list of active leaves
        
        # Initial prediction (log odds) - start with 0
        self.raw_predictions_ = np.zeros(self.n_samples_)
        
        rng = check_random_state(self.random_state)
        
        # Loop until max leaves reached
        while len(self.leaves_) < self.max_leaf_forest:
            # 1. Update gradients
            # Loss = log(1 + exp(-y * F(x)))
            # Gradient = -y / (1 + exp(y * F(x)))  (negative gradient is what we fit to)
            # Actually standard GBDT fits to negative gradient: y - p  (for y in {0,1})
            # For y in {-1, 1}: gradient is y / (1 + exp(yF))
            # Let's use y in {0, 1} formulation for familiarity.
            y_01 = np.where(y == self.classes_[1], 1, 0)
            p = 1 / (1 + np.exp(-self.raw_predictions_))
            residuals = y_01 - p
            
            # 2. Find best structural change
            best_structure_change = None
            max_gain = -np.inf
            
            # Option A: Start New Tree (Root Split)
            # Conceptually, "New Tree" is a leaf containing all samples with value 0
            # We treat this as a candidate split.
            root_indices = np.arange(self.n_samples_)
            new_tree_gain, new_tree_split = self._find_best_split(X, residuals, root_indices)
            
            # Regularization for new tree? 
            # RGF Penalties: Complexity * gamma.
            # Simplified: Just subtract constant? Or 0?
            # Let's say adding a tree is "free" but splitting deeper is penalized?
            # Or usually "New Tree" is penalized slightly more to encourage depth?
            # Johnson (2014): "Regularization of weights" + "Structural constants".
            # We'll just compare raw MSE reduction for now.
            
            if new_tree_gain > max_gain:
                max_gain = new_tree_gain
                best_structure_change = ('new_tree', new_tree_split)
                
            # Option B: Split Existing Leaf
            best_leaf_idx = -1
            
            for i, leaf in enumerate(self.leaves_):
                # If cached and valid?
                # Optimization: We should cache split for leaf, but residuals change!
                # So we must re-evaluate splits every step because target (residuals) changes.
                # This is O(Leaves * N)! Very slow, but correct for "Greedy".
                # Standard RGF fixes weights and splits?
                # "Approximate Greedy": Keep residuals fixed for a while?
                # We will do full re-calc for correctness on small datasets.
                
                gain, split = self._find_best_split(X, residuals, leaf.indices)
                
                # Penalty?
                # If we split a leaf, we add 1 leaf (net +1).
                # If we add vector tree, we add 2 leaves (net +2 from 0).
                
                if gain > max_gain:
                    max_gain = gain
                    best_structure_change = ('split_leaf', i, split)
                    
            if best_structure_change is None or max_gain <= 0:
                break
                
            # 3. Apply Change
            op_type = best_structure_change[0]
            
            if op_type == 'new_tree':
                split = best_structure_change[1]
                new_tree = RGFTree()
                
                left_indices = root_indices[split['left_mask']]
                right_indices = root_indices[split['right_mask']]
                
                # Calculate weights (Newton step on residuals)
                # w = sum(r) / (sum(p*(1-p)) + lambda)
                w_left = self._calculate_weight(residuals[split['left_mask']], p[split['left_mask']])
                w_right = self._calculate_weight(residuals[split['right_mask']], p[split['right_mask']])
                
                root = RGFNode(0, root_indices, is_leaf=False)
                root.feature_index = split['feature_index']
                root.threshold = split['threshold']
                
                l_node = RGFNode(1, left_indices, value=w_left, is_leaf=True)
                r_node = RGFNode(1, right_indices, value=w_right, is_leaf=True)
                
                root.left = l_node
                root.right = r_node
                
                new_tree.root = root
                new_tree.leaves = [l_node, r_node]
                
                self.trees_.append(new_tree)
                self.leaves_.extend([l_node, r_node])
                
                # Update Raw Predictions
                self.raw_predictions_[left_indices] += self.learning_rate * w_left
                self.raw_predictions_[right_indices] += self.learning_rate * w_right
                
            elif op_type == 'split_leaf':
                pass # TODO: Implement Split Leaf Logic
                leaf_idx = best_structure_change[1]
                split = best_structure_change[2]
                leaf_to_split = self.leaves_[leaf_idx]
                
                # Create children
                left_mask = split['left_mask']
                right_mask = split['right_mask']
                
                # Indices relative to X, need to map from leaf.indices
                # split['left_mask'] is boolean mask of size len(leaf.indices)
                # Wait, _find_best_split usually uses X[indices].
                
                # Let's ensure _find_best_split returns masks consistent with usage.
                
                global_indices = leaf_to_split.indices
                l_indices = global_indices[left_mask]
                r_indices = global_indices[right_mask]
                
                # Calculate weights for new leaves (delta from parent value?)
                # RGF: weights are for the specific leaf.
                # If we split L into L1, L2.
                # Old prediction was V_L. New is V_L1, V_L2.
                # The "step" added to prediction is (V_L1 - V_L) and (V_L2 - V_L).
                # Simpler: This implementation treats each tree as adding to the score.
                # So if we split a leaf in a tree, we are modifying that tree.
                # Leaf value changes.
                # BUT we already updated raw_predictions_ with V_L.
                # So we need to subtract V_L and add V_L1.
                # Or just add (V_L1 - V_L).
                # The "residuals" are calculated based on CURRENT predictions (including V_L).
                # So if we calculate weight on residuals, we get `delta` directly.
                
                w_left_delta = self._calculate_weight(residuals[l_indices], p[l_indices])
                w_right_delta = self._calculate_weight(residuals[r_indices], p[r_indices])
                
                # Updates
                leaf_to_split.is_leaf = False
                leaf_to_split.feature_index = split['feature_index']
                leaf_to_split.threshold = split['threshold']
                
                l_node = RGFNode(leaf_to_split.depth + 1, l_indices, value=leaf_to_split.value + w_left_delta, is_leaf=True)
                r_node = RGFNode(leaf_to_split.depth + 1, r_indices, value=leaf_to_split.value + w_right_delta, is_leaf=True)
                
                leaf_to_split.left = l_node
                leaf_to_split.right = r_node
                
                # Update global lists
                # Remove old leaf, add new ones
                self.leaves_.pop(leaf_idx) # This index changes! Need to be careful with loop index.
                # Actually we used `enumerate` in finder loop, so idx is valid for that moment.
                # But `best_structure_change` holds idx.
                self.leaves_.append(l_node)
                self.leaves_.append(r_node)
                
                # Update predictions
                self.raw_predictions_[l_indices] += self.learning_rate * w_left_delta
                self.raw_predictions_[r_indices] += self.learning_rate * w_right_delta
                
        return self

    def _find_best_split(self, X, residuals, indices):
        # Scan features, find split minimizing MSE of residuals
        # Mean of gradients in leaf approx opt weight (if hessian=1).
        # Gain = G_L^2/H_L + G_R^2/H_R - G_P^2/H_P
        # Here H ~= 1 (or count). so Sum(r)^2 / Count.
        # This is standard CART regression gain.
        
        X_subset = X[indices]
        r_subset = residuals[indices]
        
        best_gain = -1
        best_split = None
        
        n_samples = len(indices)
        if n_samples < self.min_samples_leaf * 2:
            return -1, None
            
        # Pre-calc sum
        G_total = np.sum(r_subset)
        H_total = n_samples # Approx constant hessian
        
        current_score = (G_total**2) / (H_total + self.l2_regularization)
        
        # Check a few features randomly or all? Greedy = all.
        # Speed up: Max features?
        n_features = X.shape[1]
        
        for feat in range(n_features):
            values = X_subset[:, feat]
            
            # Sort for exact split
            sorted_idx = np.argsort(values)
            sorted_X = values[sorted_idx]
            sorted_r = r_subset[sorted_idx]
            
            # Scan
            G_left = 0
            H_left = 0
            
            # Simple linear scan
            for i in range(n_samples - 1):
                G_left += sorted_r[i]
                H_left += 1
                
                # Check valid split
                if H_left < self.min_samples_leaf: continue
                if (n_samples - H_left) < self.min_samples_leaf: break
                
                if sorted_X[i] == sorted_X[i+1]: continue
                
                G_right = G_total - G_left
                H_right = H_total - H_left
                
                score = (G_left**2)/(H_left + self.l2_regularization) + (G_right**2)/(H_right + self.l2_regularization)
                gain = score - current_score
                
                if gain > best_gain:
                    best_gain = gain
                    best_split = {
                        'feature_index': feat,
                        'threshold': (sorted_X[i] + sorted_X[i+1])/2,
                        'left_mask': values <= (sorted_X[i] + sorted_X[i+1])/2, # Original X_subset order
                        'right_mask': values > (sorted_X[i] + sorted_X[i+1])/2
                    }
                    
        return best_gain, best_split

    def _calculate_weight(self, r, p):
        # Newton step: sum(r) / (sum(p*(1-p)) + lambda)
        numerator = np.sum(r)
        denominator = np.sum(p * (1 - p)) + self.l2_regularization
        return numerator / denominator

    def predict_proba(self, X):
        check_is_fitted(self, ['trees_'])
        X = check_array(X)
        self.raw_predictions_ = np.zeros(X.shape[0])
        
        # Re-accumulate? Or we could have just stored model?
        # We need to run X through all trees.
        for tree in self.trees_:
            self._apply_tree(tree.root, X)
            
        p = 1 / (1 + np.exp(-self.raw_predictions_))
        return np.vstack([1-p, p]).T
        
    def _apply_tree(self, node, X, indices=None):
        # Recursive apply.
        # This is slow in Python.
        # Just for verification.
        if indices is None: indices = np.arange(X.shape[0])
        
        if node.is_leaf:
            self.raw_predictions_[indices] += node.value * self.learning_rate
            return
            
        mask_left = X[indices, node.feature_index] <= node.threshold
        mask_right = ~mask_left
        
        if np.any(mask_left):
            self._apply_tree(node.left, X, indices[mask_left])
        if np.any(mask_right):
            self._apply_tree(node.right, X, indices[mask_right])

    def predict(self, X):
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]
