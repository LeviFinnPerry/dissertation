import numpy as np

class Sampling:
    def __init__(self, rho, n_rho, scales, scale_order):
        """Set up draws for accuracy and scale correlations
        Args:
            rho (dict): Pairwise correlations
            n_rho (int): sample size of screening correlations
            scales (dict): screening scales
            scale_order (list): scale keys
        """
        self.rho = rho
        self.n_rho = n_rho
        self.scales = scales
        self.scale_order = scale_order
        self.rng = np.random.default_rng(1606009)
        
        self.se_beta, self.sp_beta = self.accuracy_beta()
        self.se_centre, self.sp_centre = self.se_sp_centre()
        
    def set_beta(self):
        for scale in self.scales.values():
            scale["sensitivity_beta"] = (scale["tp"] + 0.5, scale["fn"] + 0.5)
            scale["specificity_beta"] = (scale["tn"] + 0.5, scale["fp"] + 0.5)   
        
    def accuracy_beta(self):
        """sensitivity and specificity beta parameters in scale order
        Returns:
            list: beta distributed sensitivities
            list: beta distibuted specificities
        """
        self.set_beta()
        se_beta = [self.scales[s]["sensitivity_beta"] for s in self.scale_order]
        sp_beta = [self.scales[s]["specificity_beta"] for s in self.scale_order]
        return se_beta, sp_beta
    
    def se_sp_centre(self):
        """Calculate the means of the sensitivity and specificity beta distributions
        Returns:
            list: means of sensitivities
            list: means of specificities
        """
        se = [a / (a + b) for a, b in self.se_beta]
        sp = [a / (a + b) for a, b in self.sp_beta]
        return np.array(se), np.array(sp)
    
    def draw_beta(self, a, b):
        """Draw one value from a beta distribution
        Args:
            a (float): First beta shape parameter
            b (float): Second beta shape parameter
        Returns:
            float: A random draw from Beta(a, b)
        """
        return self.rng.beta(a, b)
    
    def draw_fisher(self, rho):
        """Draw a correlation on the Fisher z scale using its normal approximation
        Args:
            float: Correlation of screening scales
        Returns:
            float: A normally distributed draw centered at the transformed correlation.
        """
        return self.rng.normal(np.arctanh(rho), 1 / np.sqrt(self.n_rho - 3))
    
    def back_transform(self, zr):
        """Convert a Fisher z value back to the correlation scale
        Args:
            zr (array): Correlation values on the Fisher z scale.
        Returns:
            array: Correlation values in [-1, 1].
        """
        return np.tanh(zr)
    
    def sample(self):
        """Draw scale sensitivities, specificities, and pairwise correlations
        Returns:
            array: Sensitivity 
            array: Specificity arrays
            dict: sampled correlations
        """
        se = np.array([self.draw_beta(a, b) for a, b in self.se_beta])
        sp = np.array([self.draw_beta(a, b) for a, b in self.sp_beta])
        rho = {k: self.back_transform(self.draw_fisher(v)) 
               for k, v in self.rho.items()}
        return se, sp, rho