from scipy.stats import norm, multivariate_normal
import numpy as np

class Covariance:
    def __init__(self, p, pi, rho, combinations, pairs):
        """Store probabilities and scale-dependence inputs.
        Args:
            p (array): positive test probabilities by condition state and screening scale
            pi (array): Condition prevalence for the condition states.
            rho (dict): Pairwise correlations between screening scales
            combinations (array): Binary screening-result patterns.
            pairs (list): Tuples containing three scale combinations
        """
        self.p = p
        self.pi = pi
        self.rho = rho
        self.combs = combinations
        self.pairs = pairs
        
        self.pobs, self.f, self.k, self.phi = self.conditional_dependence_covariance()
    
    def overall_positive(self):
        """Overall positivity rate for each screening scale
           P_j = sum_c pi(c) * p_j(c)
        Returns:
            array: Marginal positive test probability for each screening scale
        """
        return self.pi @ self.p
    
    def both_positive(self, P_j, P_jj, j, jj):
        """Joint probability that both screening scales test positive
           P^{obs}_{jj'} = Phi_2(Phi^{-1}(P_j), Phi^{-1}(P_{j'}); rho_{jj'})
        Args:
            P_j (float): Overall positive test probability for the first scale.
            P_jj (float): Overall positive test probability for the second scale.
            j (int): Index of the first screening scale
            jj (int): Index of the second screening scale
        Returns:
            float: Joint positive-test probability under bivariate normal correlation
        """
        r = self.rho[j, jj]
        return multivariate_normal(
            mean=[0, 0], cov=[[1, r], [r, 1]]
            ).cdf([norm.ppf(P_j), norm.ppf(P_jj)])
    
    def total_k(self, pobs, P_j, P_jj):
        """Overall covariance for two binary scales
           k^{total}_{jj'} = P^{obs}_{jj'} - P_j * P_{j'}
        Args:
            pobs (float): Overall probability that both scales test positive
            P_j (float): Overall positive test probability for the first scale
            P_jj (float): Overall positive test probability for the second scale
        Returns:
            float: Covariance between the two binary test results
        """
        return pobs-P_j*P_jj
    
    def between_k(self, P_j, P_jj, j, jj):
        """Part of covariance due to comorbidity
           k^{between}_{jj'} = sum_c pi(c) * p_j(c) * p_{j'}(c) - P_j * P_{j'}
        Args:
            P_j (float): Overall positive test probability for the first scale
            P_jj (float): Overall positive test probability for the second scale
            j (int): Index of the first screening scale.
            jj (int): Index of the second screening scale.
        Returns:
            float: Covariance attributable to variation in condition state.
        """
        return np.sum(self.pi*self.p[:, j]*self.p[:, jj])-P_j*P_jj
    
    def k_bar(self, total, between):
        """Average positive covariance overlap
           /bar{k}_{jj'} = max(0, k^{total}_{jj'} - k^{between}_{jj'})
        Args:
            total (float): Total covariance between the two test results
            between (float): Covariance from condition correlation
        Returns:
            float: Average covariance remaining
        """
        return np.maximum(0, total - between)
    
    def max_k(self, j, jj):
        """Maximum covariance for each condition from pair of screening scales
           M_{jj'}(c) = min(p_j, p_{j'}) - p_j * p_{j'}
        Args:
            j (int): Index of the first screening scale.
            jj (int): Index of the second screening scale.
        Returns:
            array: Maximum possible positive covariance for each condition state
        """
        return np.minimum(self.p[:, j], self.p[:, jj]) - self.p[:, j] * self.p[:, jj]
    
    def share_f(self, k_bar, M):
        """Fraction of maximum covariance used
           f_{jj'} = /bar{k}_{jj'} / M_{jj'}(c)
        Args:
            k_bar (float): Average covariance
            M (array): Maximum positive covariance for each condition state
        Returns:
            float: Fraction of the prevalence-weighted maximum covariance used.
        """
        M_jj = np.sum(np.ravel(self.pi) * np.ravel(M))
        return float(k_bar / M_jj)
    
    def state_k(self, f, M):
        """Overlap spread over condition states
        k_{jj'}(c) = f_{jj'} * M_{jj'}(c)
        Args:
            f (float): Fraction of maximum covariance to apply
            M (array): Maximum positive covariance for each condition state
        Returns:
            array: Covariance assigned to each condition state
        """
        return f * M
    
    def pair_sign(self, j, jj, k):
        """Pattern by condition sign and covariance
           phi(t_j, t_{j'}|c) = (-1)^(t_j+t_{j'})*k_{jj'}(c)
        Args:
            j (int): Index of the first screening scale.
            jj (int): Index of the second screening scale.
            k (dict): Covariance given a condition state
        Returns:
            array: Signed covariance contribution for each result pattern and condition state
        """
        pattern_sign = (-1.0)**(self.combs[:, j] + self.combs[:, jj])
        return pattern_sign[:, None] * k[(j, jj)][None, :]
    
    def conditional_dependence(self, m, signs):
        """Conditional dependence for each screening scale pattern given condition state
           phi(t|c) = sum_{j, j'} k_{jj'}(c) * (-1)^(t_j+t_{j'}) * m_{j''}(t_{j''}|c)
        Args:
            m (array): Conditional probability of each screening-result pattern
                for each condition state and screening scale.
            signs (dict): Signed covariance arrays
        Returns:
            array: Conditional dependence for each result pattern and condition state.
        """
        return np.sum(signs[(j, jj)] * m[:, :, jjj]
                      for (j, jj, jjj) in self.pairs)
    
    def conditional_dependence_covariance(self, m):
        """Calculate pairwise covariance allocations and their dependence correction.
        Args:
            m (array): Conditional probability of each screening-result pattern
                for each condition state and screening scale.
        Returns:
            pobs (dict): Joint positive test probabilities
            f (dict): Fractions of maximum covariance used
            k (dict): Condition state covariance arrays
            phi (array): Conditional dependence for each result pattern and condition state
        """
        P = self.overall_positive()
        k, signs, f, pobs = {}, {}, {}, {}
        
        for (j, jj, _) in self.pairs:
            pobs[(j, jj)] = self.both_positive(P[j], P[jj], j, jj)
            bar_k = self.k_bar(
                self.total_k(pobs[(j, jj)], P[j], P[jj]),
                self.between_k(self.p, P[j], P[jj], j, jj)
            )
            M = self.max_k(self.p, j, jj)
            f[(j, jj)] = self.share_f(bar_k, M)
            k[(j, jj)] = self.state_k(f[(j, jj)], M)
            signs[(j, jj)] = self.pair_sign(j, jj, k)
        
        phi = self.conditional_dependence(m, signs)
        
        return pobs, f, k, phi