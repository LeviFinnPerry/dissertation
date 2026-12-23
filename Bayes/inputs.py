import numpy as np

class InputsBayes:
    COMBINATIONS = np.array([
            (0,0,0), (0,0,1), 
            (0,1,0), (0,1,1),
            (1,0,0), (1,0,1),
            (1,1,0), (1,1,1)
        ])
    
    def __init__(self, ipf_table, likelihood_table, test_table):
        self.input = self.inputs(ipf_table, likelihood_table, test_table)
    
    def prior(self, ipf_table):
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
        return {
            "priors": self.prior(ipf_table),
            "likelihoods": likelihood_table,
            "tests": test_table
        }