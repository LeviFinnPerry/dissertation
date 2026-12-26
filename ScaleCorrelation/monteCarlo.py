import numpy as np
import pandas as pd
from ScaleCorrelation.inputs import InputSC
from ScaleCorrelation.sampling import Sampling
from ScaleCorrelation.screeningCorrelation import ScreeningCorrelation

class MonteCarloSC:
    def __init__(self, ipf_table, b=5000):
        """Get inputs and run the Monte Carlo simulation
        Args:
            ipf_table (DataFrame): Condition prevalence
            b (int, optional): Number of Monte Carlo draws. Defaults to 5000.
        """
        self.ipf_table = ipf_table
        self.b = b
        self.inp = InputSC(self.ipf_table)
        self.samp = Sampling(self.inp.rho, self.inp.n_rho, self.inp.SCALES, self.inp.SCALE_ORDER)
        
        self.output = self.monte_carlo()
    
    def no_tables(self, rej):
        """Raise an error when no valid Monte Carlo draws
        Args:
            rej (dict): Counts of rejected draws and reason
        Raises:
            RuntimeError: If every Monte Carlo draw was rejected
        """
        reasons = ", ".join(f"{reason}: {count}" for reason, count in rej.items())
        raise RuntimeError(
            f"No valid Monte Carlo draws kept out of {self.b}"
            f"Rejected draws: {reasons or 'none'}"
        )
        
    def scales(self):
        """Get screening accuracy estimates and confidence intervals
        Returns:
            dict: Sensitivity and specificity estimates for each scale.
        """
        return {
            scale: {
                "sensitivity": self.inp.SCALES[scale]["sensitivity"],
                "sensitivity_ci": (
                    self.inp.SCALES[scale]["sen_ci_low"],
                    self.inp.SCALES[scale]["sen_ci_high"]
                ),
                "specificity": self.inp.SCALES[scale]["specificity"],
                "specificity_ci": (
                    self.inp.SCALES[scale]["spe_ci_low"],
                    self.inp.SCALES[scale]["spe_ci_high"]
                ),
            }
            for scale in self.inp.SCALE_ORDER
        }
        
    def states(self):
        """Create labels for test and condition states
        Returns:
            index: Test state
            index: condition-state 
        """
        state_labels = [tuple(map(int, state)) for state in self.inp.COMBINATIONS]
        test_patterns = pd.Index(state_labels, name="Test state", tupleize_cols=False)
        condition_states = pd.Index(state_labels, name="Condition state", tupleize_cols=False)
        return test_patterns, condition_states
        
    def accuracy(self, tables, single_run):
        """Summarize Monte Carlo probability tables and their intervals.
        Args:
            tables (array): Conditional probability table from each kept draw.
            single_run (dict): Results from the deterministic screening run.
        Returns:
            array: percentiles
            DataFrame: median table
            DataFrame: single run P(t|c) table
            DataFrame: single run P(t) table
            DataFrame: P(t|c) percentiles table
            array: test probability percentiles
            DataFrame: P(t) table percentiles
            
        """
        test_patterns, condition_states = self.states()
        
        ci = np.percentile(tables, [2.5, 50, 97.5], axis=0)
        pt_draws = tables @ np.asarray(self.inp.pi)
        pt_ci = np.percentile(pt_draws, [2.5, 50, 97.5], axis=0)
        
        median_table = pd.DataFrame(
            ci[1],
            index=test_patterns,
            columns=condition_states
        )
        single_run_table = pd.DataFrame(
            single_run["P(t|c)"],
            index=test_patterns,
            columns=condition_states
        )
        single_pt_table = pd.DataFrame(
            {"P(t)": single_run["P(t)"]},
            index=test_patterns
        )
        test_state_labels = list(test_patterns)
        condition_state_labels = list(condition_states)
        ci_table = pd.DataFrame({
            "Test state": [
                state
                for state in test_state_labels
                for _ in condition_state_labels
            ],
            "Condition state": condition_state_labels * len(test_state_labels),
            "2.5th percentile": ci[0].ravel(),
            "50th percentile": ci[1].ravel(),
            "97.5th percentile": ci[2].ravel(),
        })
        pt_table = pd.DataFrame(
            {
                "2.5th percentile": pt_ci[0],
                "50th percentile": pt_ci[1],
                "97.5th percentile": pt_ci[2]
            },
            index=test_patterns
        )
        return ci, median_table, single_run_table, single_pt_table, ci_table, pt_ci, pt_table
    
    def print_results(self, output):
        """Print the Monte Carlo estimates and confidence intervals.
        Args:
            output (dict): Monte Carlo results
        """
        se_c, sp_c = self.samp.se_sp_centre()
        print(f"Beta centres Se: {se_c}, Sp: {sp_c} \n")
        print(f"Kept: {output["n_kept"]}, rejected {output["rejected"]} \n")
        print(f"Lam percentiles: {np.percentile(output["lam"], [2.5, 50, 97.5])} \n")
        print(f"Single run table (tests/conditions): \n {output["single_run_table"]} \n")
        print(f"Single-run test probabilities: \n {output["single_pt_table"]} \n")
        print(f"Monte Carlo table confidence intervals: \n {output["ci_table"]} \n")
        print(f"Interval width, widest cell: {(output["ci"][2] - output["ci"][0]).max()}")
        print(f"Test probabilities: \n {output["pt_table"]}")
        print(f"Interval width, widest row: {(output["pt_ci"][2] - output["pt_ci"][0]).max()}")
    
    def monte_carlo(self):
        """Run Monte Carlo draws
        Returns:
            dict: Accuracy estimates, probability tables, intervals and accepted/rejected draw counts.
        """
        tables, lams, rej = [], [], {}
        
        sc = ScreeningCorrelation(self.ipf_table, self.inp.se, self.inp.sp, self.inp.rho)
        single_run, _ = sc.results
        
        for _ in range(self.b):
            se, sp, rho = self.samp.sample()
            screening = ScreeningCorrelation(self.ipf_table, se, sp, rho)
            out, why = screening.results
            
            if out is None:
                rej[why] = rej.get(why, 0) + 1
                continue
            bad = [k for k, v in out["checks"].items() if not v]
            if bad:
                rej[bad[0]] = rej.get(bad[0], 0) + 1
                continue
            tables.append(out["P(t|c)"])
            lams.append(out["lambda"])
            
        if not tables:
            self.no_tables(rej)
            
        tables = np.array(tables)
        scales = self.scales()
        (
            ci,
            median_table,
            single_run_table,
            single_pt_table,
            ci_table,
            pt_ci,
            pt_table
        ) = self.accuracy(tables, single_run)
        
        output = dict(
            accuracy=scales,
            ci=ci,
            single_run=single_run,
            single_run_table=single_run_table,
            single_pt_table=single_pt_table,
            median_table=median_table,
            ci_table=ci_table,
            pt_ci=pt_ci,
            pt_table=pt_table,
            lam=np.array(lams),
            n_kept=len(tables),
            rejected=rej
        )
        
        self.print_results(output)
        return output
        
        