# Imports
import numpy as np

class InputIPF:
    def __init__(self):
        self.p_conds = {
            "p_anx":{"value": 0.112, "ci_low": 0.108, "ci_high": 0.116, "n": None},
            "p_dep":{"value": 0.163, "ci_low": 0.158, "ci_high": 0.168, "n": None},
            "p_adhd":{"value": 0.0258, "ci_low": 0.0151, "ci_high": 0.0445, "n": None}    
        }
        self.pair_conds = {
            "anx_dep": {"value": 0.67, "n": 1275, "se": None},
            "dep_anx": {"value": 0.63, "n": 1363, "se": None},
            "anx_adhd": {"value": 0.13, "n": 158, "se": None},
            "adhd_anx": {"value": 0.095, "n": None, "se": 0.014},
            "dep_adhd": {"value": 0.22, "n": 158, "se": None},
            "adhd_dep": {"value": 0.094, "n": None, "se": 0.023},
        }
        self.z = 1.96        # Confidence interval Z-score
        self.update_inputs()
        
    def n_from_ci(self, p, ci_low, ci_high):
        """Calculate an effective sample size (n) using the confidence intervals (CI) to find SE
        Args:
            p (float): probability
            ci_low (float): lower confidence interval
            ci_high (float): upper confidence interval
        Returns:
            int: n
        """
        return self.n_from_se(p, (ci_high - ci_low)/(2*self.z))

    def n_from_se(self, p, se):
        """Calculate an effective sample size (n) from the standard error (SE)
        Args:
            p (float): probability
            se (float): standard error
        Returns:
            int: n
        """
        return np.round((p*(1-p)/se**2)).astype(int)    # p(1-p)/se^2

    def resolve_pair_n(self, pair_cond):
        """Calculate the effective sample size for an input from SE, if no n
        Args:
            pair_cond (dict): pairwise condition correlations, n and SE
        Returns:
            int: n
        """
        if pair_cond["n"] is not None:     # If n is already supplied
            return pair_cond["n"]
        return self.n_from_se(pair_cond["value"], pair_cond["se"])
    
    def resolve_p_n(self, p_cond):
        """Calculate the effective sample size for an input from CI, if no n
        Args:
            p_cond (dict): condition prevalence, CI and n
        Returns:
            int: n
        """
        return self.n_from_ci(p_cond["value"], p_cond["ci_low"], p_cond["ci_high"])
            
    def update_inputs(self):
        """Updates the inputs where n is none
        """
        for pair_cond in self.pair_conds.values():          # Calculate n for pairwise
            pair_cond["n"] = self.resolve_pair_n(pair_cond)
            
        for p_cond in self.p_conds.values():                # Calculate n for prevalence
            p_cond["n"] = self.resolve_p_n(p_cond)
        
    
    