import pandas as pd

class IPF:
    def __init__(self, ind_table, t_anx_dep, t_anx_adhd, t_dep_adhd):
        """Creates the initial table and runs iterative proportional fitting
        Args:
            ind_table (DataFrame): Condition combination estimates assuming independence
            t_anx_dep (DataFrame): Pairwise condition combination estimates from correlation for anxiety and depression
            t_anx_adhd (DataFrame): Pairwise condition combination estimates from correlation for anxiety and ADHD
            t_dep_adhd (DataFrame): Pairwise condition combination estimates from correlation for depression and ADHD
        """
        self.t_ind = ind_table
        self.anx_dep = t_anx_dep
        self.anx_adhd = t_anx_adhd
        self.dep_adhd = t_dep_adhd
        self.m_anx = [0, 0, 1, 1]
        self.m_dep = [0, 1, 0, 1]
        
        self.base_table = self.base_ipf_table()
        
    def ipf_value(self, n_anx, n_dep, n_adhd):
        """Creates a mask to return specific value for ipf table
        Args:
            n_anx (int): anxiety (0: no, 1: yes)
            n_dep (int): depression (0: no, 1: yes)
            n_adhd (int): ADHD (0: no, 1: yes)
        Returns:
            int: value for ipf table
        """
        mask = (
            (self.t_ind["Anxiety"] == n_anx) &
            (self.t_ind["Depression"] == n_dep) &
            (self.t_ind["ADHD"] == n_adhd) 
        )
        return self.t_ind.loc[mask, "Total"].iloc[0]
    
    def ipf_values(self):
        """Finds all starting values for the table
        Returns:
            list: no adhd values
            list: adhd values
            list: total values
        """
        no_adhd = []
        adhd = []
        total = []
        
        for i in range(4):
            no_adhd.append(self.ipf_value(self.m_anx[i], self.m_dep[i], 0))
            adhd.append(self.ipf_value(self.m_anx[i], self.m_dep[i], 1))
            total.append(no_adhd[i] + adhd[i])
        
        return no_adhd, adhd, total
                        
        
    def base_ipf_table(self):
        """Creates initial ipf table before iterations
        Returns:
            DataFrame: initial ipf table
        """
        no_adhd, adhd, total = self.ipf_values()
        
        return pd.DataFrame(
            {
                "Anxiety": self.m_anx,
                "Depression": self.m_dep,
                "ADHD: 0": no_adhd,
                "ADHD: 1": adhd,
                "Total": total,
            }
        )
        
    def ipf_iteration(self):
        pass
    
    def final_table(self, cycle):
        pass
        
    