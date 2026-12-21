import pandas as pd

class Factors:
    def __init__(self):
        self.cond_options = {
            "Anxiety": [0, 1],
            "Depression": [0, 1],
            "ADHD": [0, 1],
        }
    
    def estimates(self, j_label, jj_label, ipf_table):
        """Currently estimated proportion for the condition pair
        Args:
            j_label (string): condition c_j name
            jj_label (string): condition c_j' name
            ipf_table (DataFrame): current IPF table
        Returns:
            list: estimated values
        """
        estimates = []
        
        for j_value in self.cond_options[j_label]:
            for jj_value in self.cond_options[jj_label]:
                rows = ipf_table[ipf_table[j_label] == j_value]
                if jj_label == "ADHD":                          # If comparing with adhd
                    estimate = rows[f"ADHD: {jj_value}"].sum()
                else:                                           # Else format with ADHD
                    estimate = rows[rows[jj_label] == jj_value][
                        ["ADHD: 0", "ADHD: 1"]
                    ].sum().sum()
                estimates.append(estimate)
        
        return estimates
    
    def goals(self, j_label, jj_label, j_jj):
        """Get the goal values from the pairwise estimates table
        Args:
            j_label (string): condition c_j name
            jj_label (string): condition c_j' name
            j_jj (DataFrame): pairwise estimate table
        Returns:
            list: goal values to fit towards
        """
        goals = []
        
        for j_value in self.cond_options[j_label]:
            for jj_value in self.cond_options[jj_label]:
                goals.append(j_jj.iloc[j_value, jj_value])
        
        return goals
    
    def factors(self, goals, estimates):
        """Calculate the difference between the estimate and the goal values
        Args:
            goals (list): goal values
            estimates (list): estimate values
        Returns:
            list: factors to multiply ipf table by
        """
        factors = []
        
        for i in range(4):
            factors.append(goals[i] / estimates[i])
        
        return factors
    
    def calculate_factor(self, j_label, jj_label, ipf_table, j_jj):
        """Calculates and stores the factors to multiply the ipf table by
        Args:
            j_label (string): condition c_j name
            jj_label (string): condition c_j' name
            ipf_table (DataFrame): current IPF table
            j_jj (DataFrame): pairwise estimate table
        Returns:
            DataFrame: factor table
        """
        estimates = self.estimates(j_label, jj_label, ipf_table)
        goals = self.goals(j_label, jj_label, j_jj)
        
        return pd.DataFrame(
            {
                j_label: [0, 0, 1, 1],
                jj_label: [0, 1, 0, 1],
                "Estimate": estimates,
                "Goal": goals,
                "Factor": self.factors(goals, estimates)
            }
        )