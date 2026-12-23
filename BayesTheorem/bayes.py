import pandas as pd
from BayesTheorem.inputs import InputsBayes

class Bayes:
    def __init__(self, ipf_table, single_table, pt_table):
        """Initialise inputs and calculate posterior
        Args:
            ipf_table (DataFrame): Prevalence estimates P(c)
            single_table (DataFrame): Condition state and test pattern likelihood P(t|c). 
            pt_table (DataFrame): Test probability P(t)
        """
        inputs = InputsBayes(ipf_table, single_table, pt_table)
        self.posterior = self.bayes(inputs.input)
        
        
    def bayes(self, inputs):
        """Calculate the posterior with bayes theorem
           P(c|t) = (P(t|c) * P(c))/ P(t)
        Args:
            inputs (dict): prior, likelihood and test probability
        Returns:
            DataFrame: posterior
        """
        output = inputs["likelihoods"].copy()
        
        for test_pattern in range(len(output.index)):
            for condition_state in range(len(output.columns)):
                output.iloc[test_pattern, condition_state] = (
                    inputs["likelihoods"].iloc[test_pattern, condition_state]
                    * inputs["priors"][output.columns[condition_state]]
                    / inputs["tests"].iloc[test_pattern, 0]
                )
        return pd.DataFrame(output)
