import pandas as pd
import numpy as np
from inputs import InputIPF

class PairwiseComorbidity:
    def __init__(self, p_conds, pair_conds):
        """Calculates the pairwise comorbidity rates in each pairwise direction, calculates mean and sets pairwise tables
        Args:
            p_conds (dict): condition probabilities
            pair_conds (dict): pairwise condition correlations"""
        self.p_conds = p_conds
        self.pair_conds = pair_conds
        
        # Run pairwise comorbidity
        self.pairwise_comorbidity()
        self.calc_geometric_means()
        self.set_tables()
        
    def get_value(self, cond, is_pair=False):
        """Gets the value associated to the condition from the dictionary
        Args:
            cond (string): condition or pair to select
            is_pair (bool): probability or correlation selection
        """
        if is_pair:
            return self.pair_conds[cond]["value"]
        if not is_pair:
            return self.p_conds[cond]["value"]
        
    def pairwise_comorbidity(self):
        """Set the pairwise comorbidity rates based on condition prevalence and pairwise correlation"""
        self.anx_dep = self.get_value("p_dep") * self.get_value("anx_dep", True)
        self.dep_anx = self.get_value("p_anx") * self.get_value("dep_anx", True)
        self.anx_adhd = self.get_value("p_adhd") * self.get_value("anx_adhd", True)
        self.adhd_anx = self.get_value("p_anx") * self.get_value("adhd_anx", True)
        self.dep_adhd = self.get_value("p_adhd") * self.get_value("dep_adhd", True)
        self.adhd_dep = self.get_value("p_dep") * self.get_value("adhd_dep", True)

    def geometric_mean(self, j_jj, jj_j):
        """Calculate the geometric mean between pairwise comorbidity directions
        Args:
            p_j_jj (float): P(c_j|c_j') Probability of having condition c_j given having condition c_j'
            p_jj_j (float): P(c_j'|c_j) Probability of having condition c_j' given having condition c_j
        Returns:
            float: square root of the product of P(c_j|c_j') and P(c_j'|c_j)
        """
        return np.sqrt(j_jj * jj_j)
    
    def calc_geometric_means(self):
        """Calculates geometric mean from each direction of pairwise comorbidity"""
        self.p_anx_dep = self.geometric_mean(self.anx_dep, self.dep_anx)
        self.p_anx_adhd = self.geometric_mean(self.anx_adhd, self.adhd_anx)
        self.p_dep_adhd = self.geometric_mean(self.dep_adhd, self.adhd_dep)
        
    def set_table(self, j_label, jj_label, p_j, p_jj, p_j_jj):
        """Formats pairwise comorbidity results as a seed table
        Args:
            j_label (string): Label for condition c_j
            jj_label (string): Label for condition c_j'
            p_j (float): Population proportion of condition c_j
            p_jj (float): Population proportion of condition c_j'
            p_j_jj (float): P(c_j, c_j') Pairwise correlation mean
        Returns:
            DataFrame: Complete pairwise estimates including absence of condtions c_j and c_j'
        """
        return pd.DataFrame(
            {
                f"{jj_label}: 0": [
                    1 - p_j - p_jj + p_j_jj,
                    p_j - p_j_jj,
                    1 - p_jj,
                ],
                f"{jj_label}: 1": [
                    p_jj - p_j_jj,
                    p_j_jj,
                    p_jj
                ],
                "Total": [
                    1 - p_j,
                    p_j,
                    1
                ],
            }, index=[f"{j_label}: 0", f"{j_label}: 1", "Total"]
        )
    
    def set_tables(self):
        """Sets each pairwise comorbidity seed table for each pairwise combination"""
        self.t_anx_dep = self.set_table("Depression", "Anxiety", self.get_value("p_dep"), self.get_value("p_anx"), self.p_anx_dep)
        self.t_anx_adhd = self.set_table("ADHD", "Anxiety", self.get_value("p_adhd"), self.get_value("p_anx"), self.p_anx_adhd)
        self.t_dep_adhd = self.set_table("ADHD", "Depression", self.get_value("p_adhd"), self.get_value("p_dep"), self.p_dep_adhd)
    
i = InputIPF()
p = PairwiseComorbidity(i.p_conds, i.pair_conds)
print(p.t_dep_adhd)