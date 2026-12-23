import numpy as np

class InputsBayes:
    COMBINATIONS = np.array([
            (0,0,0), (0,0,1), 
            (0,1,0), (0,1,1),
            (1,0,0), (1,0,1),
            (1,1,0), (1,1,1)
        ])
    
    def __init__(self, ipf_table, likelihood_table, test_table):
        """Format inputs for bayes calculation
        Args:
            ipf_table (DataFrame): Prevalence estimates P(c)
            likelihood_table (DataFrame): Condition state and test pattern likelihood P(t|c). 
            test_table (DataFrame): Test probability P(t)
        """
        self.input = self.inputs(ipf_table, likelihood_table, test_table)
    
    def prior(self, ipf_table):
        """Convert prior into a table with condition states
        Args:
            ipf_table (DataFrame): prevalence estimates
        Returns:
            dict: prevalence estimates
        """
        t = ipf_table
        
        return {
            (anxiety, depression, adhd): t.loc[
                (t["Anxiety"] == anxiety) &
                (t["Depression"] == depression),
                f"ADHD: {adhd}"
            ].iloc[0]
            for anxiety, depression, adhd in self.COMBINATIONS
        }

    def inputs(self, ipf_table, likelihood_table, test_table):
        """Formats inputs into a dictionary
        Args:
            ipf_table (DataFrame): Prevalence estimates P(c)
            likelihood_table (DataFrame): Condition state and test pattern likelihood P(t|c). 
            test_table (DataFrame): Test probability P(t)
        Returns:
            dict: bayes theorem inputs
        """
        return {
            "priors": self.prior(ipf_table),
            "likelihoods": likelihood_table,
            "tests": test_table
        }