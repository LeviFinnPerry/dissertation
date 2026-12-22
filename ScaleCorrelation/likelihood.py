class Likelihood:
    def __init__(self, m):
        """Calculate baseline probability for the screening scale patterns given the condition states
        Args:
            m (array): conditional result probabilities
        """
        self.m = m
        self.t_base = self.baseline()
        
    def baseline(self):
        """Calculate baseline probability by multiplying the conditional probability across three scales
           P_0(t|c) = prod_j m_j(t_j|c)
        Returns:
            array: probability assuming independence for each result pattern and condition state
        """
        return self.m.prod(axis=2)
    
    def likelihood(self, phi, lam):
        """Calculate the likelihood using conditional dependence of scale correlation
           P(t|c) = P_0(t|c) + phi * lam
        Args:
            phi (array): Conditional dependence
            lam (float or array): Factor scaling the dependence adjustment
        Returns:
            array: Probability for each result pattern and condition state after
                scaling conditional dependence
        """
        return self.t_base + phi * lam
    
