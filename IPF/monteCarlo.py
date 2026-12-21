from inputs import InputIPF
from pairwiseComorbidity import PairwiseComorbidity
from independence import Independence
from iterativeProportionalFitting import IPF

class MonteCarloIPF:
    def __init__(self):
        self.inp = InputIPF()
        self.pair = PairwiseComorbidity(self.inp.p_conds, self.inp.pair_conds)
        self.ind = Independence(self.inp.p_conds)
        self.ipf = IPF(self.ind.t_ind, self.pair.t_anx_dep, self.pair.t_anx_adhd, self.pair.t_dep_adhd)
        self.run_ipf()
    
    def run_ipf(self):
        self.ipf.ipf_iterations()
        print(self.ipf.final_ipf)
        
mc = MonteCarloIPF()