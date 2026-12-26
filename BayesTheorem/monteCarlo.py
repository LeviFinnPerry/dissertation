import numpy as np
import pandas as pd

from BayesTheorem.bayes import Bayes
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
        self.single_posterior = Bayes(mc_sc.ipf_table, mc_sc.output["single_run_table"], mc_sc.output["single_pt_table"]
        ).posterior
        self.independent_posterior = self.independent_bayes()
        self.output = self.run()
        self.print_output()
        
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
        """Format screening correlation tables for likelihood and probabilities
        Args:
            result (dict): results
        Return:
            DataFrame: likelihood dataframe
            DataFrame: test probability dataframe"""
        likelihoods = pd.DataFrame(
            result["P(t|c)"],
            index=self.test_patterns,
            columns=self.condition_states
        )
        test_probabilities = pd.DataFrame(
            {
                "P(t)": result["P(t)"]
            }, index=self.test_patterns
        )
        return likelihoods, test_probabilities

    def independent_bayes(self):
        """Calculate a posterior using independent IPF and screening inputs.
        Returns:
            DataFrame: Posterior using the independence prior and zero pairwise screening correlations
        Raises:
            RuntimeError: If the independent screening probabilities fails validation
        """
        rho = {pair: 0.0 for pair in self.mc_sc.inp.rho}
        screening = ScreeningCorrelation(self.mc_ipf.ipf_table, self.mc_sc.inp.se, self.mc_sc.inp.sp, rho)
        result, reason = screening.results

        if result is None:
            raise RuntimeError(f"Independent screening run failed: {reason}")
 
        failed_checks = [
            name for name, passed in result["checks"].items() if not passed
        ]
        if failed_checks:
            raise RuntimeError(
                "Independent screening run failed validation: "
                + ", ".join(failed_checks)
            )

        likelihoods, test_probabilities = self.correlation_tables(result)
        return Bayes(
            self.mc_ipf.ipf_table,
            likelihoods,
            test_probabilities
        ).posterior
    
    def posterior_checks(self):
        """Check the posterior contains valid draws
        Returns: 
            bool: If valid draws"""
        if not self.posterior_draws:
            raise RuntimeError(
                f"No valid Monte Carlo Bayes draws in {self.b}"
                f"Rejected: {self.rejected}"
            )
    
    def as_table(self, values):
        """Table formatting
        Args:
            values (dict): table values
        Returns:
            DataFrame: formatted table
        """
        return pd.DataFrame(
            values,
            index=self.test_patterns,
            columns=self.condition_states
        )
    
    def print_output(self):
        """Prints Monte Carlo Bayes output"""
        print(f"Independent posterior:\n{self.independent_posterior}\n")
        print(f"Single posterior:\n{self.single_posterior}\n")
        print(f"Kept: {self.output["n_kept"]}, rejected: {self.output["rejected"]}")
        print(f"Median posterior \n{self.output["median"]} \n")
        
    
    def run(self):
        """Run IPF, Screening Correlation and the Bayes calculation,
           by sampling inputs from the beta distributions and Fisher z scale.
        Returns:
            dict: Monte Carlo results
        """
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
            
            likehood, test_probability = self.correlation_tables(result)
            
            posterior = Bayes(prior, likehood, test_probability)
        
            self.posterior_draws.append(posterior.posterior.to_numpy())
                
        self.posterior_checks()

        draws = np.asarray(self.posterior_draws, dtype=float)
        percentiles = np.percentile(draws, [2.5, 50, 97.5], axis=0)
        
        return {
            "draws": draws,
            "lower": self.as_table(percentiles[0]),
            "median": self.as_table(percentiles[1]),
            "upper": self.as_table(percentiles[2]),
            "n_kept": len(draws),
            "rejected": self.rejected
        }