import numpy as np
import pandas as pd
from IPF.monteCarlo import MonteCarloIPF
from ScaleCorrelation.monteCarlo import MonteCarloSC
from BayesTheorem.monteCarlo import MonteCarloBayes

def save_outputs(mc_ipf, mc_sc, mc_b):
    save_files(mc_ipf, mc_sc, mc_b)
    save_metrics(mc_ipf, mc_sc, mc_b)
    
def save_files(mc_ipf, mc_sc, mc_b):
    ipf_summary, _ = mc_ipf.output
    
    tables = {
        "ipf_initial.csv": (mc_ipf.ipf_table, False),
        "ipf_fitted.csv": (mc_ipf.final_table, False),
        "ipf_monte_carlo_summary.csv": (ipf_summary, False),
        "screening_single_run.csv": (mc_sc.output["single_run_table"], True),
        "screening_single_test_probabilities.csv": (
            mc_sc.output["single_pt_table"], True
        ),
        "screening_median.csv": (mc_sc.output["median_table"], True),
        "screening_confidence_intervals.csv": (mc_sc.output["ci_table"], False),
        "screening_test_probability_intervals.csv": (
            mc_sc.output["pt_table"], True
        ),
        "bayes_independent_posterior.csv": (mc_b.independent_posterior, True),
        "bayes_single_posterior.csv": (mc_b.single_posterior, True),
        "bayes_monte_carlo_lower.csv": (mc_b.output["lower"], True),
        "bayes_monte_carlo_median.csv": (mc_b.output["median"], True),
        "bayes_monte_carlo_upper.csv": (mc_b.output["upper"], True),
    }
    
    for filename, (table, include_index) in tables.items():
        table.to_csv(f"Results/{filename}", index=include_index)
        
def save_metrics(mc_ipf, mc_sc, mc_b):
    se_centre, sp_centre = mc_sc.samp.se_sp_centre()
    
    metrics = [
        ("IPF", "accepted", len(mc_ipf.output[1])),
        ("IPF", "rejected_pairwise", mc_ipf.rejected_inputs),
        ("IPF", "rejected_convergence", mc_ipf.rejected_convergence),
        ("Screening", "kept", mc_sc.output["n_kept"]),
        ("Screening", "rejected", mc_sc.output["rejected"]),
        ("Screening", "sensitivity_beta_centres", se_centre.tolist()),
        ("Screening", "specificity_beta_centres", sp_centre.tolist()),
        ("Screening", "lambda_percentiles", 
         np.percentile(mc_sc.output["lam"], [2.5, 50, 97.5]).tolist()),
        ("Screening", "widest_cell_interval",
         float((mc_sc.output["ci"][2] - mc_sc.output["ci"][0]).max())),
        ("Screening", "widest_test_probability_interval",
         float((mc_sc.output["pt_ci"][2] - mc_sc.output["pt_ci"][0]).max())),
        ("Bayes", "kept", mc_b.output["n_kept"]),
        ("Bayes", "rejected", mc_b.output["rejected"])
    ]
    
    metrics_table = pd.DataFrame(
        [
            {
                "Phase": phase,
                "Metric": metric,
                "Value": str(value)
            } 
            for phase, metric, value in metrics
        ]
    )
    
    metrics_table.to_csv("Results/run_summary.csv", index=False)

if __name__ == "__main__":
    mc_ipf = MonteCarloIPF(b=5000)
    mc_sc = MonteCarloSC(mc_ipf.final_table, b=5000)
    mc_b = MonteCarloBayes(mc_ipf, mc_sc, b=5000)
    save_outputs(mc_ipf, mc_sc, mc_b)