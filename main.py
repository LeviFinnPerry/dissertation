from IPF.monteCarlo import MonteCarloIPF
from ScaleCorrelation.monteCarlo import MonteCarloSC
from Bayes.bayes import Bayes

if __name__ == "__main__":
    mc_ipf = MonteCarloIPF(b=10)
    mc_sc = MonteCarloSC(mc_ipf.final_table, b=10)
    bayes = Bayes(mc_sc.ipf_table, mc_sc.output["single_run_table"], mc_sc.output["single_pt_table"])
    print(bayes.posterior)