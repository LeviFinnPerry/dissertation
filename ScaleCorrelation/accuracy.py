import numpy as np

class Accuracy:
    def __init__(self, se, sp, scales, combinations):
        """Store the scale accuracies and condition-state combinations.
        Args:
            se (array): Sensitivity for each screening scale
            sp (array): Specificity for each screening scale
            scales (dict): Screening scales
            combinations (array): Binary condition state combinations
        """
        self.se = se
        self.sp = sp
        self.scales = scales
        self.combs = combinations
        
        self.p = self.positive_rate()
        self.q = self.negative_rate(self.p)
        self.result_probs = self.result_probability(self.p, self.q)
        
    def positive_rate(self):
        """Positivity rate of screening scale
           p_j(c) = Se_j if c_j = 1, 1 - sp_j if c_j = 0
        Returns:
            array: Positive test probability for each condition state combination and screening scale
        """
        return self.combs * self.se + (1 - self.combs) * (1 - self.sp)
    
    def negative_rate(self, p):
        """Negativity rate of screening scale
           q_j(c) = 1 - p_j(c)
        Args:
            p (array): Positive test probability
        Returns:
            array: Negative test probability for each condition state combination and screening scale
        """
        return 1 - p
    
    def result_probability(self, p, q):
        """Probability of observing the result given the screening scale and condition state
           m_j(t_j|c) = p^{t_j}*q^{1-t_j}
        Args:
            p (array): Positive test probability
            q (array): Negative test probability
        Returns:
            array: Result probabilities for every test result combination, condition state combination and screening scale.
        """
        t = self.combs[:, None, :]
        return p[None, :, :]**t * q[None, :, :]**(1-t) 
    
    