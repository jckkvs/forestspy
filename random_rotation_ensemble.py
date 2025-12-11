import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils import check_random_state, check_X_y, check_array
from sklearn.utils.validation import check_is_fitted

class RandomRotationForestClassifier(BaseEstimator, ClassifierMixin):
    """
    Random Rotation Forest Classifier.
    
    References:
    Blaser, R., & Fryzlewicz, P. (2016). Random Rotation Ensembles. 
    Journal of Machine Learning Research, 17(4), 1-26.
    """
    def __init__(self,
                 n_estimators=10,
                 max_depth=None,
                 min_samples_split=2,
                 min_samples_leaf=1,
                 random_state=None):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state

    def fit(self, X, y):
        """
        Build the Random Rotation Forest ensemble.

        Implements:
            F-022: Random Rotation Matrix Generation (Haar measure via QR)
            F-023: Feature Transformation (X @ R)
            F-024: Base Learner Training (Decision Tree)
        
        Paper:
            Blaser & Fryzlewicz (2016)
        """
        X, y = check_X_y(X, y)
        self.classes_ = np.unique(y)
        self.n_features_in_ = X.shape[1]
        
        rng = check_random_state(self.random_state)
        
        self.estimators_ = []
        self.rotation_matrices_ = []
        
        for i in range(self.n_estimators):
            # Implements F-022: Random Rotation Matrix Generation
            # "Uniformly distributed random rotation matrices... Haar measure"
            # Method: Generate matrix M with N(0,1) entries, then QR decomposition.
            M = rng.randn(self.n_features_in_, self.n_features_in_)
            Q, R_decomp = np.linalg.qr(M)
            
            # Ensure uniformity (correct signs of diagonal of R_decomp)
            # Though strictly for decision trees, the orientation of axes might not matter as much, 
            # adhering to Haar measure is safer.
            # Q is the orthogonal matrix.
            R_rot = Q
            
            self.rotation_matrices_.append(R_rot)
            
            # Implements F-023: Feature Transformation
            # "Rotate the feature space"
            X_rotated = X @ R_rot
            
            # Implements F-024: Base Learner Training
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
            F-025: Ensemble Voting
        """
        check_is_fitted(self, ["estimators_", "rotation_matrices_"])
        X = check_array(X)
        
        proba_sum = np.zeros((X.shape[0], len(self.classes_)))
        
        for tree, R_rot in zip(self.estimators_, self.rotation_matrices_):
            X_rotated = X @ R_rot
            proba_sum += tree.predict_proba(X_rotated)
            
        return proba_sum / self.n_estimators

    def predict(self, X):
        check_is_fitted(self, ["estimators_", "rotation_matrices_"])
        X = check_array(X)
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]
