import numpy as np
import pandas as pd

from Bayes.bayes import Bayes
from ScaleCorrelation.screeningCorrelation import ScreeningCorrelation

class MonteCarloBayes:
    def __init__(self, mc_ipf, mc_sc, b=5000):
        """Run monte carlo distribution for all calculations
        Args:
            mc_ipf (class): MonteCarloIPF
            mc_sc (class): MonteCarloSC
            b (int, optional): number of draws. Defaults to 5000.
        """
        self.mc_ipf = mc_ipf
        self.mc_sc = mc_sc
        self.b = b
        
        self.rejected = {}
        self.posterior_draws = []
        
        self.test_patterns, self.condition_states = mc_sc.states()
        self.output = self.run()
        
    def prior_table(self, probabilities):
        """Reformat the table to the condensed probability estimates
        Args:
            probabilities (DataFrame): condition prevalence
        Returns:
            DataFrame: original format condition prevalence table
        """
        states = self.mc_sc.inp.COMBINATIONS
        table = pd.DataFrame(
            states, columns=["Anxiety", "Depression", "ADHD"]
        )
        table["Total"] = probabilities
        
        table = table.pivot(
            index=["Anxiety", "Depression"],
            columns="ADHD",
            values="Total"
        )
        
        table = table.rename(
            columns={0: "ADHD: 0", 1: "ADHD: 1"}
        ).reset_index()
        
        table.columns.name = None
        table["Total"] = table["ADHD: 0"] + table["ADHD: 1"]
        
        return table[["Anxiety", "Depression", "ADHD: 0", "ADHD: 1", "Total"]]
    
    def input_checks(self, ipf_inputs, prevalence):
        """Check if the IPF inputs are valid
        Args:
            inputs (dict): drawn prevalence and pairwise estimates
            prevalence (dict): drawn prevalence and pairwise estimates
        Returns:
            bool: Whether checks pass.
        """
        if not self.mc_ipf.check_drawn_inputs(ipf_inputs):
            self.rejected["IPF input constraints"] = (
                self.rejected.get("IPF input constraints", 0) + 1
            )
            return False
        
        if prevalence is None:
            self.rejected["IPF convergence"] = (
                self.rejected.get("IPF convergence", 0) + 1
            )
            return False
        
        return True

    
    def likelihood_checks(self, result, reason):
        """Check the screening correlation inputs are valid
        Args:
            result (dict): Results
            reason (dict): rejection reasons
        Returns:
            bool: Whether checks pass.
        """
        if result is None:
            self.rejected[reason] = self.rejected.get(reason, 0) + 1
            return False
        
        failed_checks = [
            name for name, passed in result["checks"].items() if not passed
        ]
        
        if failed_checks:
            reason = failed_checks[0]
            self.rejected[reason] = self.rejected.get(reason, 0) + 1
            return False
        
        return True
        
    
    def correlation_tables(self, result):
        pass
    
    def posterior_checks(self):
        """Check the posterior contains valid draws
        Returns: 
        bool: If valid draws"""
        if not self.posterior_draws:
            raise RuntimeError(
                f"No valid Monte Carlo Bayes draws in {self.b}"
                f"Rejected: {self.rejected}"
            )
        return True
    
    def as_table(self, values):
        pass
    
    def print_output(self, output):
        pass
    
    def run(self):
        for _ in range(self.b):
            ipf_inputs = self.mc_ipf.draw_inputs()
            prevalence = self.mc_ipf.run_pipeline(ipf_inputs)
            
            if not self.input_checks(ipf_inputs, prevalence):
                continue
            
            prior = self.prior_table(prevalence)
            
            se, sp, rho = self.mc_sc.samp.sample()
            screening = ScreeningCorrelation(prior, se, sp, rho)
            result, reason = screening.results
            
            if not self.likelihood_checks(result, reason):
                continue
            
            self.posterior_checks()

