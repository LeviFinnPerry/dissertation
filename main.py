from IPF.monteCarlo import MonteCarloIPF
from ScaleCorrelation.monteCarlo import MonteCarloSC

if __name__ == "__main__":
    mc_ipf = MonteCarloIPF(b=1)
    mc_sc = MonteCarloSC(mc_ipf.ipf_table, b=5000)