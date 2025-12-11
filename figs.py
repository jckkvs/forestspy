import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils import check_random_state, check_X_y, check_array
from sklearn.utils.validation import check_is_fitted

class FIGSNode:
    def __init__(self, depth, indices, value=0.0, is_leaf=True):
        self.depth = depth
        self.indices = indices
        self.value = value
        self.is_leaf = is_leaf
        self.feature_index = None
        self.threshold = None
        self.left = None
        self.right = None

class FIGSClassifier(BaseEstimator, ClassifierMixin):
    """
    Fast Interpretable Greedy-Tree Sums (FIGS) Classifier.
    
    Implements:
        F-048: Greedy Sum of Trees Construction
        F-050: Interpretability Constraints (Max Rules / Max Trees)
    
    Reference:
        Tan, Y. S., Singh, C., Nasseri, K., Agarwal, A., & Yu, B. (2022). 
        Fast Interpretable Greedy-Tree Sums (FIGS).
    """
    def __init__(self,
                 max_rules=12,
                 max_trees=None, 
                 min_samples_leaf=1,
                 learning_rate=1.0, # FIGS often uses 1.0 (fit residuals directly)
                 random_state=None):
        self.max_rules = max_rules
        self.max_trees = max_trees
        self.min_samples_leaf = min_samples_leaf
        self.learning_rate = learning_rate
        self.random_state = random_state

    def fit(self, X, y):
        X, y = check_X_y(X, y)
        self.classes_ = np.unique(y)
        self.n_samples_ = X.shape[0]
        
        # Binary classification only for this implementation
        if len(self.classes_) != 2:
            raise ValueError("FIGS Simplified only supports binary classification.")
            
        # Target: 0/1 or -1/1?
        # Let's fit probability residuals directly for simplicity (L2 loss on probs).
        # This is strictly "Boosted Trees" but with structural greedy search.
        # Paper uses GBDT style.
        
        # We'll use 0/1 target.
        y_encoded = np.where(y == self.classes_[1], 1, 0)
        
        self.trees_ = []
        self.leaves_ = [] # Global list of active leaves
        
        # Initial prediction (mean)
        self.init_pred_ = np.mean(y_encoded)
        self.raw_predictions_ = np.full(self.n_samples_, self.init_pred_)
        
        rng = check_random_state(self.random_state)
        
        # Current number of rules = number of leaves
        # Initially 0 trees -> 0 rules? Or 1 rule (bias)?
        # Let's say bias doesn't count.
        # Adding a tree (root) adds 1 leaf?
        # A tree with root only has 1 leaf.
        # Splitting it -> 2 leaves (+1 net).
        # So Num Leaves = Num Splits + Num Trees.
        
        # Algorithm Loop
        # We need to reach max_rules.
        # Check iteratively.
        
        while True:
            current_rules = len(self.leaves_)
            if current_rules >= self.max_rules:
                break
                
            # If 0 trees, we MUST start a new tree.
            # But "Start New Tree" is just finding a root split for residuals.
            # If we allow "empty" root as a leaf, we can treat it same.
            
            # Calculate residuals
            residuals = y_encoded - self.raw_predictions_
            
            best_gain = -np.inf
            best_op = None # ('new_tree', split) or ('split_leaf', leaf_idx, split)
            
            # 1. Evaluate New Tree (if under max_trees limit)
            if self.max_trees is None or len(self.trees_) < self.max_trees:
                # Root candidates
                root_indices = np.arange(self.n_samples_)
                gain, split = self._find_best_split(X, residuals, root_indices)
                if gain > best_gain:
                    best_gain = gain
                    best_op = ('new_tree', split)
            
            # 2. Evaluate split existing leaves
            for i, leaf in enumerate(self.leaves_):
                gain, split = self._find_best_split(X, residuals, leaf.indices)
                if gain > best_gain:
                    best_gain = gain
                    best_op = ('split_leaf', i, split)
            
            if best_op is None or best_gain <= 0:
                break
                
            # Apply Op
            op_type = best_op[0]
            
            if op_type == 'new_tree':
                split = best_op[1]
                # New Tree adds 2 leaves! (Left, Right)
                # Check constraint: current + 2 <= max
                # If current=0, +2=2.
                if current_rules + 2 > self.max_rules:
                    # Can't add new tree if it adds 2 leaves and we only have space for 1?
                    # Strict enforcement.
                    pass 
                else:
                    self._apply_split_new_tree(split, residuals)
                    
            elif op_type == 'split_leaf':
                # Split leaf adds 1 leaf (1 -> 2, net +1)
                # Check constraint
                # Ensure we don't violate max_rules.
                # Actually, wait.
                # Loop condition `while len(self.leaves_) < self.max_rules` handles start.
                # But inside, we need to handle "will invalid".
                if current_rules + 1 > self.max_rules:
                     break
                
                leaf_idx = best_op[1]
                split = best_op[2]
                self._apply_split_leaf(leaf_idx, split, residuals)
        
        return self

    def _find_best_split(self, X, residuals, indices):
        # L2 Loss Gain: Sum(r)^2/N (if constant fit)
        # Gain = Score(L) + Score(R) - Score(P)
        X_subset = X[indices]
        r_subset = residuals[indices]
        
        n_samples = len(indices)
        if n_samples < self.min_samples_leaf * 2:
            return -1, None
            
        G_total = np.sum(r_subset)
        current_score = (G_total**2) / n_samples
        
        best_gain = -1
        best_split = None
        
        for feat in range(X.shape[1]):
            values = X_subset[:, feat]
            
            # Sort
            sorted_idx = np.argsort(values)
            sorted_X = values[sorted_idx]
            sorted_r = r_subset[sorted_idx]
            
            G_left = 0
            n_left = 0
            
            for i in range(n_samples - 1):
                G_left += sorted_r[i]
                n_left += 1
                
                if n_left < self.min_samples_leaf: continue
                if (n_samples - n_left) < self.min_samples_leaf: break
                if sorted_X[i] == sorted_X[i+1]: continue
                
                G_right = G_total - G_left
                n_right = n_samples - n_left
                
                score = (G_left**2)/n_left + (G_right**2)/n_right
                gain = score - current_score
                
                if gain > best_gain:
                    best_gain = gain
                    best_split = {
                        'feature_index': feat,
                        'threshold': (sorted_X[i] + sorted_X[i+1])/2,
                        'left_mask': values <= (sorted_X[i] + sorted_X[i+1])/2,
                        'right_mask': values > (sorted_X[i] + sorted_X[i+1])/2
                    }
        return best_gain, best_split

    def _apply_split_new_tree(self, split, residuals):
        # Create weights
        # Fit constant to residuals in leaf
        # v = mean(residuals)
        l_indices = split['left_mask'] # Mask relative to ALL samples for new tree?
        # NO. _find_best_split returns mask relative to SUBSET.
        # But for 'new_tree', subset IS all samples.
        # So yes.
        
        # Wait, indices in split are relative to X_subset!
        # For new_tree, X_subset = X. So mask matches.
        
        r_L = residuals[split['left_mask']]
        r_R = residuals[split['right_mask']]
        
        v_L = np.mean(r_L) * self.learning_rate
        v_R = np.mean(r_R) * self.learning_rate
        
        # Tree
        root = FIGSNode(0, np.arange(self.n_samples_), is_leaf=False)
        root.feature_index = split['feature_index']
        root.threshold = split['threshold']
        
        l_node = FIGSNode(1, np.where(split['left_mask'])[0], value=v_L, is_leaf=True)
        r_node = FIGSNode(1, np.where(split['right_mask'])[0], value=v_R, is_leaf=True)
        
        root.left = l_node
        root.right = r_node
        
        self.trees_.append(root)
        self.leaves_.extend([l_node, r_node])
        
        # Update raw preds
        self.raw_predictions_[l_node.indices] += v_L
        self.raw_predictions_[r_node.indices] += v_R

    def _apply_split_leaf(self, leaf_idx, split, residuals):
        # We split an existing leaf.
        # The leaf currently predicts value V_old.
        # New leaves will predict V_old + delta_L, V_old + delta_R.
        # Residuals are y - (Prediction).
        # We fit delta to residuals in that leaf.
        
        leaf = self.leaves_[leaf_idx]
        global_indices = leaf.indices
        
        # split['left_mask'] is relative to leaf.indices
        l_mask_local = split['left_mask']
        r_mask_local = split['right_mask']
        
        l_global = global_indices[l_mask_local]
        r_global = global_indices[r_mask_local]
        
        # Residuals for these subsets
        # Note: residuals passed to function were global?
        # Yes. So we need to index them.
        res_L = residuals[l_global]
        res_R = residuals[r_global]
        
        delta_L = np.mean(res_L) * self.learning_rate
        delta_R = np.mean(res_R) * self.learning_rate
        
        # Update Leaf
        leaf.is_leaf = False
        leaf.feature_index = split['feature_index']
        leaf.threshold = split['threshold']
        
        # New nodes.
        # Note: Value stored in node is the *contribution*.
        # But this implementation sums all trees.
        # If we modify a leaf in a tree, we are changing that tree.
        # V_new_L = V_old + delta_L
        
        v_L = leaf.value + delta_L
        v_R = leaf.value + delta_R
        
        l_node = FIGSNode(leaf.depth + 1, l_global, value=v_L, is_leaf=True)
        r_node = FIGSNode(leaf.depth + 1, r_global, value=v_R, is_leaf=True)
        
        leaf.left = l_node
        leaf.right = r_node
        
        # Remove old leaf, add new
        self.leaves_.pop(leaf_idx)
        self.leaves_.append(l_node)
        self.leaves_.append(r_node)
        
        # Update global preds
        # We add delta!
        self.raw_predictions_[l_global] += delta_L
        self.raw_predictions_[r_global] += delta_R

    def predict(self, X):
        X = check_array(X)
        preds = np.full(X.shape[0], self.init_pred_)
        
        for tree in self.trees_:
            self._add_tree_preds(tree, X, preds)
            
        # Threshold at 0.5
        return np.where(preds >= 0.5, self.classes_[1], self.classes_[0])

    def _add_tree_preds(self, node, X, preds, indices=None):
        if indices is None: indices = np.arange(X.shape[0])
        
        if node.is_leaf:
            preds[indices] += node.value
            return
            
        mask_left = X[indices, node.feature_index] <= node.threshold
        mask_right = ~mask_left
        
        if np.any(mask_left):
            self._add_tree_preds(node.left, X, preds, indices[mask_left])
        if np.any(mask_right):
            self._add_tree_preds(node.right, X, preds, indices[mask_right])

    def score(self, X, y):
        from sklearn.metrics import accuracy_score
        return accuracy_score(y, self.predict(X))
