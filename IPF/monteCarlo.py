import numpy as np
import pandas as pd

from IPF.inputs import InputIPF
from IPF.pairwiseComorbidity import PairwiseComorbidity
from IPF.independence import Independence
from IPF.iterativeProportionalFitting import IPF


class MonteCarloIPF:
    def __init__(self, threshold=1e-5, max_iterations=100, b=5000):
        """Initialises the inputs
        Args:
            threshold (float, optional): deviation threshold. Defaults to 1e-5
            max_iterations (int, optional): maximum iterations for IPF. Defaults to 100
            b (int, optional): number of monte carlo draws. Defaults to 5000.
        """
        self.inp = InputIPF()
        self.rng = np.random.default_rng(seed=1606009)
        self.threshold = threshold
        self.max_iterations = max_iterations
        self.ipf_table, self.final_table = self.prevalence_tables()
        self.output = self.monte_carlo(b)
        
    def prevalence_tables(self):
        """Create the starting and fitted prevalence tables.
        Returns:
            tuple: Independence starting table and fitted table
        Raises:
            RuntimeError: If IPF does not converge.
        """
        pair = PairwiseComorbidity(self.inp.p_conds, self.inp.pair_conds)
        ind = Independence(self.inp.p_conds)
        ipf = IPF(ind.t_ind, pair.t_anx_dep, pair.t_anx_adhd, pair.t_dep_adhd)
        initial_table = ipf.ipf_table.copy()
        ipf.ipf_iterations(self.threshold, self.max_iterations)

        if ipf.dev.empty or len(ipf.dev) == self.max_iterations:
            raise RuntimeError(
                f"IPF did not converge within {self.max_iterations} iterations"
            )

        fitted_table = ipf.final_ipf.pivot(
            index=["Anxiety", "Depression"],
            columns="ADHD",
            values="Total"
        )
        fitted_table = fitted_table.rename(
            columns={0: "ADHD: 0", 1: "ADHD: 1"}
        ).reset_index()
        fitted_table["Total"] = fitted_table["ADHD: 0"] + fitted_table["ADHD: 1"]
        fitted_table = fitted_table[
            ["Anxiety", "Depression", "ADHD: 0", "ADHD: 1", "Total"]
        ]
        return initial_table, fitted_table

    def beta_from_n(self, p, n):
        """Draws proportion using a beta distribution
        Args:
            p (float): proportion
            n (int): sample size
        Returns:
            float: beta distribution of n
        """
        x = p * n
        return self.rng.beta(x + 0.5, n - x + 0.5)

    def check_pairwise(self, j, jj, j_jj, jj_j):
        """Checks joint probability draw
        Args:
            j (float): probability of condition c_j
            jj (float): probability of condition c_j'
            j_jj (float): probability of c_j given c_j'
            jj_j (float): probability of c_j' given c_j
        Returns:
            bool: probability is in range
        """
        joint = np.sqrt((j_jj * jj) * (jj_j * j))
        lower = max(0.0, j + jj - 1.0)
        upper = min(j, jj)
        return lower <= joint <= upper

    def check_drawn_inputs(self, inputs):
        """Checks whether all drawn pairwise estimates in range
        Args:
            inputs (dict): drawn prevalence and pairwise estimates
        Returns:
            bool: draws in range
        """
        checks = (
            self.check_pairwise(
                inputs["p_anx"],
                inputs["p_dep"],
                inputs["anx_dep"],
                inputs["dep_anx"],
            ),
            self.check_pairwise(
                inputs["p_anx"],
                inputs["p_adhd"],
                inputs["anx_adhd"],
                inputs["adhd_anx"],
            ),
            self.check_pairwise(
                inputs["p_dep"],
                inputs["p_adhd"],
                inputs["dep_adhd"],
                inputs["adhd_dep"],
            ),
        )
        return all(checks)

    def draw_inputs(self):
        """Draws all prevalence and pairwise inputs
        Returns:
            dict: beta-distributed input draws
        """
        inputs = {}

        for key, entry in self.inp.p_conds.items():
            inputs[key] = self.beta_from_n(entry["value"], entry["n"])

        for key, entry in self.inp.pair_conds.items():
            inputs[key] = self.beta_from_n(entry["value"], entry["n"])

        return inputs
   
    def run_pipeline(self, inputs):
        """Runs one input draw through IPF
        Args:
            inputs (dict): drawn prevalence and pairwise estimates
        Returns:
            array or None: prevalence estimates, or None if IPF cannot converge
        """
        p_conds = {}
        for key, entry in self.inp.p_conds.items():
            p_conds[key] = entry.copy()
            p_conds[key]["value"] = inputs[key]

        pair_conds = {}
        for key, entry in self.inp.pair_conds.items():
            pair_conds[key] = entry.copy()
            pair_conds[key]["value"] = inputs[key]

        ind = Independence(p_conds)
        pair = PairwiseComorbidity(p_conds, pair_conds)
        ipf = IPF(ind.t_ind, pair.t_anx_dep, pair.t_anx_adhd, pair.t_dep_adhd)
        ipf.ipf_iterations(self.threshold, self.max_iterations)

        if ipf.dev.empty or len(ipf.dev) == self.max_iterations:
            return None

        final = ipf.final_ipf.sort_values(["Anxiety", "Depression", "ADHD"]).reset_index(drop=True)
        return final["Total"].to_numpy()
    
    def store_results(self, results_list):
        """Stores the results of the Monte Carlo IPF iterations
        Args:
            results_list (list): results of IPF
        Returns:
            DataFrame: Estimated proportions with percentiles
            array: Result for each IPF run
        """
        results = np.asarray(results_list)
        percentiles = np.percentile(results, [2.5, 50, 97.5], axis=0)
        
        conditions = []
        for anxiety in (0, 1):
            for depression in (0, 1):
                for adhd in (0, 1):
                    conditions.append({
                        "Anxiety": anxiety,
                        "Depression": depression,
                        "ADHD": adhd,
                    })
        
        summary = pd.DataFrame(conditions)
        summary["2.5%"] = percentiles[0]
        summary["Median"] = percentiles[1]
        summary["97.5%"] = percentiles[2]
        
        return summary, results

    def print_results(self, summary, results, rejected_inputs, rejected_convergence):
        """Prints the final table, each IPF run and the rejection rate of inputs and convergence
        Args:
            summary (DataFrame): Final table with percentiles
            results (array): Each IPF run
            rejected_inputs (int): Number of draws failed from inputs out of range
            rejected_convergence (int): Number of draws failed from not converging
        """
        self.rejected_inputs = rejected_inputs
        self.rejected_convergence = rejected_convergence
        print(f"Initial IPF Result: \n {self.ipf_table.to_string(index=False)}")
        print(f"Fitted IPF Result: \n {self.final_table.to_string(index=False)}")
        print(f"Monte Carlo Result: \n {summary.to_string(index=False)}")
        print(f"Accepted: {len(results)}")
        print(f"Rejected (pairwise): {rejected_inputs}")
        print(f"Rejected (convergence): {rejected_convergence}")

    def monte_carlo(self, b):
        """Collects completed IPF draws and calculates percentiles
        Args:
            b (int): number of draws
            seed (int): random-number generator seed
        Returns:
            DataFrame: percentile summary 
            array: accepted draws
        """
        results = []
        attempts = 0
        rejected_inputs = 0
        rejected_convergence = 0

        while attempts < b:
            attempts +=1
            
            inputs = self.draw_inputs()

            if not self.check_drawn_inputs(inputs):
                rejected_inputs += 1
                continue

            outcome = self.run_pipeline(inputs)
            if outcome is None:
                rejected_convergence += 1
                continue

            results.append(outcome)
            

        summary, results = self.store_results(results)
        
        self.print_results(summary, results, rejected_inputs, rejected_convergence)

        return summary, results
