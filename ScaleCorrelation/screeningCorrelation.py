from ScaleCorrelation.inputs import InputSC
from ScaleCorrelation.accuracy import Accuracy
from ScaleCorrelation.covariance import Covariance
from ScaleCorrelation.likelihood import Likelihood
from ScaleCorrelation.checks import Checks

class ScreeningCorrelation:
    def __init__(self, ipf_table, se, sp, rho):
        """screening inputs and calculate result
        Args:
            ipf_table (DataFrame): estimated condition prevalence
            se (array): Sensitivity 
            sp (array): Specificity 
            rho (dict): Pairwise correlations
        """
        self.inp = InputSC(ipf_table)
        self.check = Checks(self.inp.COMBINATIONS)
        self.results = self.run(se, sp, rho)
        
    def checks(self, l, lam, effective_f):
        """Feasibility checks
        Args:
            l (array): Conditional probabilities of test patterns by condition state
            lam (float): Dependence scaling factor
            effective_f (dict): overlap fractions
        Returns:
            dict: validation results
        """
        return {
            "f<=1": all(
                self.check.overlap_cap(v) for v in effective_f.values()
            ),
            "P>=0": self.check.non_negative(l),
            "cols=1": self.check.column_sum(l),
            "margins": all(self.check.margin(l, self.acc.p, j) for j in range(3)),
            "k": all(self.check.k_recovered(l, self.acc.p, self.cov.k[(j, jj)], lam, 
                                            j, jj) for (j, jj, _) in self.inp.PAIRS)
        }
            
    def reproduced(self, l):
        """Calculate pairwise overlap for each screening pair
        Args:
            l (array): Conditional probabilities of test patterns by condition state
        Returns:
            dict: Reproduced overlaps
        """
        return {
            (j, jj): self.check.overlap_reproduced(self.inp.pi, l, self.cov.pobs[(j, jj)], j, jj)
            for (j, jj, _) in self.inp.PAIRS
        }
    
    def run(self, se, sp, rho):
        """Run conditional screening probabilities.
        Args:
            se (array): Sensitivity 
            sp (array): Specificity 
            rho (dict): Pairwise correlations 
        Returns:
            dict: Results
            string: rejection reason
        """
        if not self.check.valid(se, sp):
            return None, "Invalid Se/Sp"
        
        self.acc = Accuracy(se, sp, self.inp.SCALES, self.inp.COMBINATIONS)
        self.cov = Covariance(self.acc.p, self.inp.pi, rho, self.acc.m, self.inp.COMBINATIONS, self.inp.PAIRS)
        self.like = Likelihood(self.acc.m)
        
        lam = self.check.lam_max(self.like.t_base, self.cov.phi)
        l = self.like.likelihood(self.cov.phi, lam)
        effective_f = {
            pair: lam * value for pair, value in self.cov.f.items()
        }
        checks = self.checks(l, lam, effective_f)
        reproduced = self.reproduced(l)
        
        return {
            "P(t|c)": l,
            "P_0(t|c)": self.like.t_base,
            "P_0(t)": self.like.t_base @ self.inp.pi,
            "P(t)": l @ self.inp.pi,
            "lambda": lam,
            "f": effective_f,
            "checks": checks,
            "reproduced": reproduced
        }, None
        
    
        
        
        