import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.tree import DecisionTreeClassifier
from sklearn.decomposition import PCA
from sklearn.utils import resample, check_random_state, check_X_y, check_array
from sklearn.utils.validation import check_is_fitted
from sklearn.exceptions import NotFittedError

class RotationForestClassifier(BaseEstimator, ClassifierMixin):
    """
    Rotation Forest Classifier.
    
    References:
    Rodriguez, J. J., Kuncheva, L. I., & Alonso, C. J. (2006). Rotation forest: A new classifier ensemble method.
    IEEE transactions on pattern analysis and machine intelligence, 28(10), 1619-1630.
    """
    def __init__(self,
                 n_estimators=10,
                 n_features_per_subset=3,
                 max_depth=None,
                 min_samples_split=2,
                 min_samples_leaf=1,
                 bootstrap=True,
                 random_state=None):
        self.n_estimators = n_estimators
        self.n_features_per_subset = n_features_per_subset
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.bootstrap = bootstrap
        self.random_state = random_state

    def fit(self, X, y):
        """
        Build the Rotation Forest ensemble of trees from the training set (X, y).

        Implements:
            F-017: Feature Splitting (K subsets)
            F-018: PCA Transformation per Subset
            F-019: Rotation Matrix Construction (Sparse)
            F-020: Base Learner Training (Decision Tree)
        
        Paper:
            Rodriguez et al. (2006), "Rotation Forest: A New Classifier Ensemble Method"
            Section 3, Algorithm 1.
        """
        X, y = check_X_y(X, y)
        self.classes_ = np.unique(y)
        self.n_features_in_ = X.shape[1]
        
        rng = check_random_state(self.random_state)
        
        self.estimators_ = []
        self.rotation_matrices_ = []
        
        for i in range(self.n_estimators):
            # Implements F-017: Split features into K subsets
            # "Split F into K subsets... disjoint"
            # We want random partition of features
            feature_indices = np.arange(self.n_features_in_)
            rng.shuffle(feature_indices)
            
            # Subsets
            subsets = []
            for j in range(0, self.n_features_in_, self.n_features_per_subset):
                subset = feature_indices[j : j + self.n_features_per_subset]
                subsets.append(subset)
            
            # Implements F-019: Build Rotation Matrix R
            # "Construct a rotation matrix R... rearrange the columns of R"
            R = np.zeros((self.n_features_in_, self.n_features_in_), dtype=float)
            
            # Track where we are filling in columns of R
            col_ptr = 0
            
            for subset in subsets:
                # Get dataset for this subset
                X_subset = X[:, subset]
                
                # Implements F-018: PCA / Axis Rotation
                # "Select a bootstrap sample from X... compute stats... run PCA"
                if self.bootstrap:
                     # "Bootstrap sample of size N" (Algorithm 1, Step 2a)
                    X_boot, y_boot = resample(X_subset, y, random_state=rng, replace=True)
                    pca_data = X_boot
                else:
                    pca_data = X_subset
                    
                pca = PCA(random_state=rng)
                pca.fit(pca_data)
                
                # Components: (n_components, n_features_in_subset)
                # Store coefficients in R block
                n_comps = pca.components_.shape[0]
                n_feats_sub = pca.components_.shape[1] 
                
                # Transpose to align for X @ R
                # "The coefficients of the principal components... stored in matrix C_ij"
                R[np.ix_(subset, range(col_ptr, col_ptr + n_comps))] = pca.components_.T
                
                col_ptr += n_comps
            
            # Manual Mutation: Force Identity to verify tests fail/degrade
            # R = np.eye(self.n_features_in_)
                
            self.rotation_matrices_.append(R)
            
            # 3. Transform X
            # "Compute X' = X @ R^a" (Algorithm 1, Step 6)
            X_rotated = X @ R
            
            # Implements F-020: Train Base Learner
            # "Train a base classifier D_i on (X', y)" (Algorithm 1, Step 7)
            tree = DecisionTreeClassifier(max_depth=self.max_depth,
                                          min_samples_split=self.min_samples_split,
                                          min_samples_leaf=self.min_samples_leaf,
                                          random_state=rng)
            tree.fit(X_rotated, y)
            self.estimators_.append(tree)
            
        return self

    def predict_proba(self, X):
        """
        Predict class probabilities.
        
        Implements:
            F-021: Ensemble Voting / Averaging
        """
        check_is_fitted(self, ["estimators_", "rotation_matrices_"])
        X = check_array(X)
        
        # Sum probas
        proba_sum = np.zeros((X.shape[0], len(self.classes_)))
        
        # "Calculate d_ij(x) ... assign x to the class with the largest confidence"
        for tree, R in zip(self.estimators_, self.rotation_matrices_):
            X_rotated = X @ R
            proba_sum += tree.predict_proba(X_rotated)
            
        return proba_sum / self.n_estimators

    def predict(self, X):
        # Helper for hard predictions
        check_is_fitted(self, ["estimators_", "rotation_matrices_"])
        X = check_array(X)
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]
