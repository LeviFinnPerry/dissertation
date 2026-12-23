from IPF.monteCarlo import MonteCarloIPF
from ScaleCorrelation.monteCarlo import MonteCarloSC
from BayesTheorem.monteCarlo import MonteCarloBayes

if __name__ == "__main__":
    mc_ipf = MonteCarloIPF(b=10)
    mc_sc = MonteCarloSC(mc_ipf.final_table, b=10)
    mc_b = MonteCarloBayes(mc_ipf, mc_sc, b=10)