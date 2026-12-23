from Bayes.inputs import InputsBayes

class Bayes:
    def __init__(self, ipf_table, single_table, pt_table):
        inputs = InputsBayes(ipf_table, single_table, pt_table)
        self.posterior = self.bayes(inputs.input)
        
        
    def bayes(self, inputs):
        output = inputs["likelihoods"].copy()
        
        for test_pattern in range(len(output.index)):
            for condition_state in range(len(output.columns)):
                output.iloc[test_pattern, condition_state] = (
                    inputs["likelihoods"].iloc[test_pattern, condition_state]
                    * inputs["priors"][output.columns[condition_state]]
                    / inputs["tests"].iloc[test_pattern, 0]
                )
        return output