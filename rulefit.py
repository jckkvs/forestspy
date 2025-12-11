
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, ClassifierMixin, TransformerMixin
from sklearn.ensemble import GradientBoostingRegressor, GradientBoostingClassifier
from sklearn.linear_model import LassoCV, LogisticRegressionCV
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted
from sklearn.tree import _tree
from copy import deepcopy

class RuleCondition:
    """
    Represents a single condition in a rule (e.g. x1 <= 0.5)
    """
    def __init__(self, feature_index, threshold, operator, feature_name=None):
        self.feature_index = feature_index
        self.threshold = threshold
        self.operator = operator # "<=" or ">"
        self.feature_name = feature_name

    def __repr__(self):
        name = self.feature_name if self.feature_name else f"feature_{self.feature_index}"
        return f"{name} {self.operator} {self.threshold:.4f}"

    def transform(self, X):
        if self.operator == "<=":
            return X[:, self.feature_index] <= self.threshold
        else:
            return X[:, self.feature_index] > self.threshold

    def __eq__(self, other):
        return (self.feature_index == other.feature_index and 
                self.threshold == other.threshold and 
                self.operator == other.operator)

    def __hash__(self):
        return hash((self.feature_index, self.threshold, self.operator))


class Rule:
    """
    Represents a rule as a conjunction of conditions.
    """
    def __init__(self, conditions, prediction_value=0.0):
        self.conditions = set(conditions)
        self.support = 0.0
        self.coefficient = 0.0
        self.importance = 0.0
        self.prediction_value = prediction_value

    def transform(self, X):
        # Applies rule to X. Returns binary vector.
        # Start with all True
        res = np.ones(X.shape[0], dtype=bool)
        for cond in self.conditions:
            res &= cond.transform(X)
        return res.astype(float)

    def __repr__(self):
        return " & ".join([str(c) for c in self.conditions])

    def __eq__(self, other):
        return self.conditions == other.conditions

    def __hash__(self):
        return hash(frozenset(self.conditions))


# Implements: F-011 | Rule Extraction
def _extract_rules_from_tree(tree, feature_names=None):
    """
    Traverse a sklearn Tree and extract rules from *every* node (internal and leaf).
    Friedman 2008: "each node... produces a rule"
    """
    tree_ = tree.tree_
    feature = tree_.feature
    threshold = tree_.threshold
    
    rules = []
    
    def recurse(node_id, current_conditions):
        # Add rule corresponding to current path (if not root)
        if len(current_conditions) > 0:
            # Prediction value of this node (impurity reduction or value?)
            # Friedman uses this rule as a feature. 
            # We treat the path as the rule.
            # Support will be calculated later globally.
            rule = Rule(current_conditions, prediction_value=tree_.value[node_id][0][0])
            rules.append(rule)
            
        # If leaf, stop
        if feature[node_id] == _tree.TREE_UNDEFINED:
            return
            
        # Left child (<=)
        left_child = tree_.children_left[node_id]
        cond_left = RuleCondition(feature[node_id], threshold[node_id], "<=", 
                                  feature_names[feature[node_id]] if feature_names is not None else None)
        recurse(left_child, current_conditions + [cond_left])
        
        # Right child (>)
        right_child = tree_.children_right[node_id]
        cond_right = RuleCondition(feature[node_id], threshold[node_id], ">",
                                   feature_names[feature[node_id]] if feature_names is not None else None)
        recurse(right_child, current_conditions + [cond_right])
        
    recurse(0, [])
    return rules


class RuleFit(BaseEstimator):
    """
    RuleFit algorithm (Friedman & Popescu 2008).
    Extracts rules from an ensemble of trees and fits a sparse linear model (Lasso).
    """
    def __init__(self, 
                 tree_size=4, 
                 sample_fract='default', 
                 max_rules=2000, 
                 memory_par=0.01, 
                 rfmode='regress', 
                 lin_standardise=True, 
                 lin_trim_quantile=0.025,
                 exp_rand_tree_size=True, 
                 random_state=None,
                 tree_generator=None):
        self.tree_size = tree_size
        self.sample_fract = sample_fract
        self.max_rules = max_rules
        self.memory_par = memory_par
        self.rfmode = rfmode
        self.lin_standardise = lin_standardise
        self.lin_trim_quantile = lin_trim_quantile
        self.exp_rand_tree_size = exp_rand_tree_size
        self.random_state = random_state
        self.tree_generator = tree_generator

    def fit(self, X, y, feature_names=None):
        # Implements: F-010 | Rule Generation (Base)
        X, y = check_X_y(X, y)
        self.n_features_in_ = X.shape[1]
        self.feature_names_ = feature_names
        
        if self.tree_generator is None:
            n_estimators = 50 # heuristic or based on max_rules
            n_estimators = int(self.max_rules / self.tree_size) # approx
            if n_estimators < 2: n_estimators = 2
            
            if self.rfmode == 'regress':
                self.tree_generator = GradientBoostingRegressor(n_estimators=n_estimators, 
                                                                max_depth=self.tree_size, 
                                                                learning_rate=0.01,
                                                                random_state=self.random_state)
            else:
                self.tree_generator = GradientBoostingClassifier(n_estimators=n_estimators, 
                                                                 max_depth=self.tree_size, 
                                                                 learning_rate=0.01,
                                                                 random_state=self.random_state)
                                                                 
        self.tree_generator.fit(X, y)
        
        # Implements: F-011 | Rule Extraction
        self.rules_ = []
        if hasattr(self.tree_generator, 'estimators_'):
            # GBDT estimators_ is list of (n_estimators, 1) ndarray of trees for regression/binary
            estimators = self.tree_generator.estimators_.flatten()
            for tree in estimators:
                new_rules = _extract_rules_from_tree(tree, feature_names=self.feature_names_)
                self.rules_.extend(new_rules)
        else:
            pass
            
        # Reference implementation unique-ifies rules here
        # Using set of rules (class Rule needs __eq__ and __hash__)
        self.rules_ = list(set(self.rules_))
        
        # Implements: F-012 | Winsorization & F-013 | Linear Transformation
        # Calculate these regardless of rules, for the linear features
        self.winsor_min_ = np.percentile(X, self.lin_trim_quantile * 100, axis=0)
        self.winsor_max_ = np.percentile(X, (1 - self.lin_trim_quantile) * 100, axis=0)
        X_linear = np.clip(X, self.winsor_min_, self.winsor_max_)
        
        self.linear_mean_ = np.mean(X_linear, axis=0)
        self.linear_std_ = np.std(X_linear, axis=0)
        self.linear_std_[self.linear_std_ == 0] = 1.0
        X_linear = (X_linear - self.linear_mean_) / self.linear_std_

        # Implements: F-012 | Rule Support
        if len(self.rules_) > 0:
            X_rules = np.zeros((X.shape[0], len(self.rules_)))
            to_remove = []
            for i, rule in enumerate(self.rules_):
                rule_feature = rule.transform(X)
                support = np.mean(rule_feature)
                rule.support = support
                X_rules[:, i] = rule_feature
                
            # Standardize Rules
            self.rule_std_ = np.std(X_rules, axis=0)
            # Avoid div by zero
            self.rule_std_[self.rule_std_ == 0] = 1.0
            X_rules = X_rules / self.rule_std_
            
            X_combined = np.hstack([X_linear, X_rules])
        else:
            X_combined = X_linear
        
        # Adapting CV for small datasets
        n_samples = X.shape[0]
        cv_val = 5
        if n_samples < 5:
            cv_val = n_samples if n_samples > 1 else 2 # Minimal CV
            
        # Implements: F-014 | Sparse Learning (Lasso)
        if self.rfmode == 'regress':
            self.lasso_ = LassoCV(cv=cv_val, random_state=self.random_state)
            self.lasso_.fit(X_combined, y)
            self.coef_ = self.lasso_.coef_
            self.intercept_ = self.lasso_.intercept_
        else:
            self.lasso_ = LogisticRegressionCV(cv=cv_val, penalty='l1', solver='liblinear', random_state=self.random_state)
            self.lasso_.fit(X_combined, y)
            self.coef_ = self.lasso_.coef_[0]
            self.intercept_ = self.lasso_.intercept_[0]
            
        return self

    def predict(self, X):
        # Implements: F-015 | Prediction
        check_is_fitted(self, ['rules_', 'lasso_'])
        X = check_array(X)
        
        # 1. Linear Part Winsorization & Standardization
        X_linear = np.clip(X, self.winsor_min_, self.winsor_max_)
        X_linear = (X_linear - self.linear_mean_) / self.linear_std_
        
        # 2. Rules Part
        if len(self.rules_) > 0:
            X_rules = np.zeros((X.shape[0], len(self.rules_)))
            for i, rule in enumerate(self.rules_):
                X_rules[:, i] = rule.transform(X)
            X_rules = X_rules / self.rule_std_
            
            X_combined = np.hstack([X_linear, X_rules])
        else:
            X_combined = X_linear
            
        # 3. Predict via Lasso
        pred = self.lasso_.predict(X_combined)
        return pred

class RuleFitRegressor(RuleFit):
    def __init__(self, **kwargs):
        super().__init__(rfmode='regress', **kwargs)
        
class RuleFitClassifier(RuleFit):
    def __init__(self, **kwargs):
        super().__init__(rfmode='classify', **kwargs)

    def predict(self, X):
        return super().predict(X)
        
    def predict_proba(self, X):
        check_is_fitted(self, ['rules_', 'lasso_'])
        X = check_array(X)
        # Replicated logic from predict (refactor possible)
        X_linear = np.clip(X, self.winsor_min_, self.winsor_max_)
        X_linear = (X_linear - self.linear_mean_) / self.linear_std_
        
        if len(self.rules_) > 0:
            X_rules = np.zeros((X.shape[0], len(self.rules_)))
            for i, rule in enumerate(self.rules_):
                X_rules[:, i] = rule.transform(X)
            X_rules = X_rules / self.rule_std_
            X_combined = np.hstack([X_linear, X_rules])
        else:
            X_combined = X_linear
            
        return self.lasso_.predict_proba(X_combined)
