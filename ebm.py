
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, ClassifierMixin
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted
from sklearn.tree import DecisionTreeRegressor
from itertools import combinations
import warnings

# Implements: F-001 | Nori 2019, "Feature Bucketing"
def _quantize_features(X, max_bins=256):
    """
    Discretize continuous features into bins.
    
    Args:
        X: Input data (n_samples, n_features)
        max_bins: Maximum number of bins
        
    Returns:
        X_binned: Binned data (integers)
        bin_edges: List of bin edges for each feature
    """
    n_features = X.shape[1]
    bin_edges = []
    X_binned = np.zeros(X.shape, dtype=np.int32)
    
    for i in range(n_features):
        col = X[:, i]
        unique_vals = np.unique(col)
        if len(unique_vals) <= max_bins:
            # Already discrete enough, mapped to rank order
            # But standardized approach: use quantiles
            bins = unique_vals
            # If too many unique, use quantiles
        else:
            percentiles = np.linspace(0, 100, max_bins + 1)[1:-1]
            bins = np.percentile(col, percentiles)
            bins = np.unique(bins) # Remove duplicates
            
        # bins serves as edges. digitize returns 0..len(bins)
        # 0: < bins[0]
        # 1: bins[0] <= x < bins[1]
        X_binned[:, i] = np.digitize(col, bins)
        bin_edges.append(bins)
        
    return X_binned, bin_edges

# Implements: F-004 | Nori 2019, "Interaction Detection" (FAST-like)
def _fast_interaction_detection(X_binned, residuals, max_interactions=10, min_samples_leaf=2):
    """
    Detects pairwise interactions using a FAST-like heuristic on residuals.
    We compute a 2D histogram/grid on residuals and check for non-additive patterns.
    High variance in 2D grid cells suggests interaction.
    """
    n_features = X_binned.shape[1]
    interactions = []
    
    # Calculate main effect variance to normalize? 
    # FAST algorithm details: 
    # 1. Build 2D histogram of residuals.
    # 2. Calculate "interaction score" (e.g. comparing joint fit vs marginals).
    
    # Simplified approach: Train a shallow 2D tree (stump) on residuals for each pair
    # and measure variance reduction. This is "FAST" enough and robust.
    
    pairs = list(combinations(range(n_features), 2))
    scores = []
    
    for (f1, f2) in pairs:
        # Construct 2D feature
        # We just need to fit a tree and see if it helps explain residuals
        # that main effects couldn't.
        
        # Use a small number of samples for speed if needed, but for now full.
        X_pair = X_binned[:, [f1, f2]]
        
        # Train a simple DecisionTree with max_leaf_nodes=4 (2 splits)
        # If the features interact, a tree dependent on both should reduce variance.
        # But wait, we want to know if f(x1, x2) != f(x1) + f(x2).
        # Residuals *already* have main effects removed.
        # So any structure left in X_pair residuals is by definition interaction (or noise).
        
        dt = DecisionTreeRegressor(max_depth=2, min_samples_leaf=min_samples_leaf)
        dt.fit(X_pair, residuals)
        
        # Score is improvement in MSE (or Variance Reduction)
        pred = dt.predict(X_pair)
        current_mse = np.mean((residuals - pred)**2)
        base_mse = np.mean(residuals**2)
        score = base_mse - current_mse # Variance explained by interaction
        
        scores.append(((f1, f2), score))
        
    # Sort by score descending
    scores.sort(key=lambda x: x[1], reverse=True)
    
    top_interactions = [p[0] for p in scores[:max_interactions] if p[1] > 0]
    return top_interactions

class ExplainableBoostingMachine(BaseEstimator):
    """
    Base class for EBM.
    Implements GA2M: g(E[y]) = f0 + sum(fj(xj)) + sum(fij(xi, xj))
    Proprietary-ish "FAST" is approximated via 2D residual variance reduction.
    """
    def __init__(self, 
                 feature_names=None,
                 interactions=0, 
                 n_estimators=100, 
                 learning_rate=0.01, 
                 max_bins=256, 
                 max_depth=2, 
                 min_samples_leaf=2,
                 random_state=None,
                 problem_type='regression'):
        self.feature_names = feature_names
        self.interactions = interactions # int (top K) or list of pairs
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_bins = max_bins
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state
        self.problem_type = problem_type
        
    def fit(self, X, y):
        # Implements: F-002 | Cyclic Boosting Loop
        X, y = check_X_y(X, y)
        self.n_features_in_ = X.shape[1]
        
        # F-001 Bucketing
        self.X_binned_, self.bin_edges_ = _quantize_features(X, self.max_bins)
        
        # Initialize additive terms
        # term_functions_: list of [ (feature_indices, [trees]) ]
        # ACTUALLY, usually EBM stores graph/lookup tables.
        # For this implementation, we store the boosting trees for each feature to be exact.
        # And we can convert to lookup tables at the end or predict time.
        
        # Logic: 
        # 1. Main effects: For each feature j: boost ensemble of stumps/trees on just feature j.
        #    BUT standard EBM does Round-Robin:
        #    iter 1: feat 1, feat 2, ... feat k
        #    iter 2: feat 1, feat 2, ... feat k
        
        self.term_features_ = [] # List of tuples of feature indices, e.g. [(0,), (1,), (0,1)]
        self.term_boosters_ = [] # List of lists of trees: [ [tree_iter1, tree_iter2...], ... ]
        
        # 1. Setup Main Effects
        for i in range(self.n_features_in_):
            self.term_features_.append((i,))
            self.term_boosters_.append([])
            
        # Initial Prediction
        if self.problem_type == 'classification':
             # Log odds
             pos = np.sum(y == 1)
             total = len(y)
             # prevent log(0)
             pos = np.clip(pos, 1, total-1) 
             self.intercept_ = np.log(pos / (total - pos))
             pred = np.full(len(y), self.intercept_)
        else:
             self.intercept_ = np.mean(y)
             pred = np.full(len(y), self.intercept_)
             
        # 2. Main Effects Cyclic Boosting
        # Implements: F-003 | Main Effect Learning
        
        for epoch in range(self.n_estimators):
            for i in range(len(self.term_features_)):
                # We only engage main effects (len=1) here initially
                # Wait, standard algorithm interleaves or does main then interaction.
                # Nori 2019: "training of main effects and interactions is decoupled... main effects first"
                # So loop over main effects ONLY first.
                feat_indices = self.term_features_[i]
                if(len(feat_indices) > 1): continue 
                
                # Compute residuals
                if self.problem_type == 'classification':
                    # Log loss gradient: y - p 
                    # p = 1 / (1 + exp(-pred))
                    prob = 1.0 / (1.0 + np.exp(-pred))
                    gradient = y - prob # negative gradient
                    residuals = gradient 
                else:
                    residuals = y - pred
                
                # Fit tree on THIS feature only
                # Input for tree is X_binned[:, feat_indices]
                X_feat = X[:, feat_indices] # Use original continuous or binned? 
                # DecisionTreeRegressor handles continuous well. 
                # EBM paper uses bagged trees on binned data. 
                # For "God Forest" verification, standard DecisionTreeRegressor on original X is safer precision-wise 
                # BUT "Feature Bucketing" is F-001. Let's use X (original) for splitting precision, 
                # OR X_binned for speed. 
                # Let's use X (original) to maximize "correctness" of splits unless specific 'lookup' is required.
                # Wait, EBM speed comes from binning.
                # Let's use ORIGINAL X for the tree fitting to ensure accurate thresholds, 
                # but we bin for 'FAST' detection later.
                
                tree = DecisionTreeRegressor(max_depth=self.max_depth, 
                                             min_samples_leaf=self.min_samples_leaf)
                tree.fit(X_feat, residuals)
                
                # Add check: Don't add if no gain? (Optional)
                self.term_boosters_[i].append(tree)
                
                # Update predictions
                update = tree.predict(X_feat) * self.learning_rate
                pred += update
                
        # 3. Interaction Detection (FAST)
        # Implements: F-004 | Interaction Detection
        # Calculate residuals from main effects model
        if self.problem_type == 'classification':
            prob = 1.0 / (1.0 + np.exp(-pred))
            residuals = y - prob
        else:
            residuals = y - pred
            
        detected_interactions = []
        if isinstance(self.interactions, int) and self.interactions > 0:
            detected_interactions = _fast_interaction_detection(
                self.X_binned_, residuals, max_interactions=self.interactions
            )
        elif isinstance(self.interactions, list):
            detected_interactions = self.interactions
            
        # 4. Interaction Boosting
        # Implements: F-005 | Pairwise Boosting
        # Add interactions to terms
        start_idx = len(self.term_features_)
        for pair in detected_interactions:
            self.term_features_.append(pair)
            self.term_boosters_.append([])
            
        # Boost interactions
        # Nori 2019: Interactions are boosted AFTER main effects are frozen?
        # Yes, "post-main-effects".
        
        for epoch in range(self.n_estimators):
            for i in range(start_idx, len(self.term_features_)):
                feat_indices = self.term_features_[i]
                
                # Re-compute residuals (as previous interaction updates change them)
                if self.problem_type == 'classification':
                    prob = 1.0 / (1.0 + np.exp(-pred))
                    gradient = y - prob 
                    residuals = gradient
                else:
                    residuals = y - pred
                    
                X_feat = X[:, feat_indices]
                
                tree = DecisionTreeRegressor(max_depth=self.max_depth, # Usually shallow for interactions too
                                             min_samples_leaf=self.min_samples_leaf)
                tree.fit(X_feat, residuals)
                
                self.term_boosters_[i].append(tree)
                
                update = tree.predict(X_feat) * self.learning_rate
                pred += update
        
        return self
        
    def predict(self, X):
        # Implements: F-006 | Additive Prediction
        check_is_fitted(self, ['term_features_', 'term_boosters_', 'intercept_'])
        X = check_array(X)
        
        pred = np.full(X.shape[0], self.intercept_)
        
        for i, feat_indices in enumerate(self.term_features_):
            boosters = self.term_boosters_[i]
            if not boosters:
                continue
            
            X_feat = X[:, feat_indices]
            
            # Sum all trees for this feature (vectorized across samples?)
            # Usually we compress trees into a lookup table here for O(1) prediction.
            # For MVP, running trees is acceptable but slower.
            # Optimization: Sum booster predictions
            
            feat_contrib = np.zeros(X.shape[0])
            for tree in boosters:
                feat_contrib += tree.predict(X_feat)
            
            pred += feat_contrib * self.learning_rate
            
        if self.problem_type == 'classification':
            # Returns class 1 if prob > 0.5
            return (pred > 0).astype(int)
        else:
            return pred
            
    def predict_proba(self, X):
        if self.problem_type != 'classification':
            raise AttributeError("predict_proba is not available for regression")
            
        check_is_fitted(self, ['term_features_', 'term_boosters_', 'intercept_'])
        X = check_array(X)
        
        # Code duplication with predict (refactor target)
        pred = np.full(X.shape[0], self.intercept_)
        
        for i, feat_indices in enumerate(self.term_features_):
            boosters = self.term_boosters_[i]
            if not boosters: continue
            X_feat = X[:, feat_indices]
            feat_contrib = np.zeros(X.shape[0])
            for tree in boosters:
                feat_contrib += tree.predict(X_feat)
            pred += feat_contrib * self.learning_rate
            
        prob = 1.0 / (1.0 + np.exp(-pred))
        return np.vstack([1.0 - prob, prob]).T


class ExplainableBoostingRegressor(ExplainableBoostingMachine):
    def __init__(self, feature_names=None, interactions=0, n_estimators=100, learning_rate=0.01, 
                 max_bins=256, max_depth=2, min_samples_leaf=2, random_state=None):
        super().__init__(feature_names=feature_names, interactions=interactions, 
                         n_estimators=n_estimators, learning_rate=learning_rate,
                         max_bins=max_bins, max_depth=max_depth, min_samples_leaf=min_samples_leaf,
                         random_state=random_state, problem_type='regression')

class ExplainableBoostingClassifier(ExplainableBoostingMachine):
    def __init__(self, feature_names=None, interactions=0, n_estimators=100, learning_rate=0.01,
                 max_bins=256, max_depth=2, min_samples_leaf=2, random_state=None):
        super().__init__(feature_names=feature_names, interactions=interactions, 
                         n_estimators=n_estimators, learning_rate=learning_rate,
                         max_bins=max_bins, max_depth=max_depth, min_samples_leaf=min_samples_leaf,
                         random_state=random_state, problem_type='classification')
