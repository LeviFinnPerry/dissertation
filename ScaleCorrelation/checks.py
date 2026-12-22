import numpy as np

class Checks:
    def __init__(self, combinations, tol=1e-10, ):
        """Store result patterns and the tolerance used by validation checks
        Args:
            combinations (array): screening result patterns
            tol (float): tolerance close to zero to avoid zero probabilities
        """
        self.comb = combinations
        self.tol = tol
        
    def lam_max(self, P_0, phi):
        """Largest phi before probability is negative
           P_0 + phi * lam >= 0
           lam <= P_0 / -phi
           where phi < 0
        Args:
            P_0 (array): Baseline probabilities for result patterns and condition states.
            phi (array): Conditional dependence
        Returns:
            float: Largest value in between zero and one that keeps all probabilities positive
        """
        neg = phi < 0
        ratio = np.where(neg, P_0 / np.where(neg, -phi, 1.0), np.inf)
        return float(np.minimum(1.0, ratio.min()))
    
    def overlap_cap(self, f):
        """Fraction of covariance overlap is less than the average covariance
           /bar{k} <= sum_c pi(c) M(c)
        Args:
            f (float): Fraction of the maximum covariance overlap used
        Returns:
            bool: Whether the fraction is less than or equal to one
        """
        return bool(f <= 1 + self.tol)
    
    def non_negative(self, l):
        """Smallest probability must be positive
           P(t|c) >= 0
        Args:
            l (array): Conditional probabilities
        Returns:
            bool: Whether every probability is above near zero.
        """
        return bool(l.min() >= self.tol)
    
    def column_sum(self, l):
        """Every condition state's probabilities sum to one
           sum_t P(t|c) = 1
        Args:
            l (array): Conditional probabilities
        Returns:
            bool: Whether the probabilities sum to one given condition state
        """
        return bool(np.allclose(l.sum(axis=0), 1))
    
    def margin(self, l, p, j):
        """The probability that one test is positive equals the positivity rate
           sum_{t: t_j=1} P(t|c) = p_j(c)
        Args:
            l (array): Conditional probabilities
            p (array): Positive test probabilities
            j (int): Index of the screening scale to check
        Returns:
            bool: Whether the marginal positive test probabilities match positivity rate
        """
        return bool(np.allclose(l[self.comb[:, j]==1].sum(axis=0), p[:, j]))
    
    def both(self, j, jj):
        """Both tests are positive
           t_j = 1, t_{j'} = 1
        Args:
            j (int): Index of the first screening scale.
            jj (int): Index of the second screening scale.
        Returns:
            array: Boolean mask selecting two positive screening scales
        """
        return (self.comb[:, j]==1) & (self.comb[:, jj]==1)
    
    def sum_both(self, l, j, jj):
        """Probability sum when both tests are positive
           sum_{t: t_j=1, t_{j'=1}} P(t|c)
        Args:
            l (array): Conditional probabilities 
            j (int): Index of the first screening scale.
            jj (int): Index of the second screening scale.
        Returns:
            array: Two positive tests probability given condition state.
        """
        return l[self.both(j, jj)].sum(axis=0)
    
    def k_recovered(self, l, p, k, lam, j, jj):
        """Recovered covariance after scaling by lambda matches pairwise likelihood
           sum_{t: t_j=1, t_{j'=1}} P(t|c) - p_j*p_{j'} = k_{jj'}(c) * lam
        Args:
            l (array): Conditional probabilities
            p (array): Positive test probabilities
            k (array): Target covariance
            lam (float): Factor to scale the target covariance
            j (int): Index of the first screening scale.
            jj (int): Index of the second screening scale.
        Returns:
            bool: If covariance recovered from l matches lam times k for all condition states
        """
        return bool(np.allclose(self.sum_both(l, j, jj)-p[:, j]*p[:, jj], lam*k))
    
    def overlap_reproduced(self, pi, l, pobs, j, jj):
        """Overlap reproduced in each pair probability
           sum_c pi(c) P(t_j=1, t_{j'}=1|c)/P^{obs}_{jj'}
        Args:
            pi (array): Prevalence weights for the condition states.
            l (array): Conditional probabilities by result pattern and condition
                state.
            pobs (float): Target overall joint positive-test probability for the
                scale pair.
            j (int): Index of the first screening scale.
            jj (int): Index of the second screening scale.
        Returns:
            float: Condition prevalence based joint positive test probability divided
                by pobs, a reproduced target has value one.
        """
        return float(np.sum(pi * self.sum_both(l, j, jj)) / pobs)
    
    def valid(self, se, sp):
        """The probability of passing the test should be higher when the condition is present
           Se_j > 1 - Sp_j
        Args:
            se (array): Sensitivity for each screening scale
            sp (array): Specificity for each screening scale
        Returns:
            bool: Whether sensitivity is greater than false positive rate
        """
        return bool(np.all(se > 1 - sp))