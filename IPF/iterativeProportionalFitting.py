import pandas as pd
from IPF.factor import Factors
from IPF.cycle import Cycles
from IPF.deviations import Deviations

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
        
        self.factor = Factors()
        self.cycle = Cycles()
        self.dev = Deviations()
        
        self.base_table = self.base_ipf_table()
        self.ipf_table = self.base_table.copy()
        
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
           
    def pairwise(self):
        """Formats pairwise tables information as a list
        Returns:
            list: pairwise tables for deviations
        """
        return [
                ("Anx Dep dev", "Anxiety", "Depression", self.anx_dep),
                ("Anx ADHD dev", "Anxiety", "ADHD", self.anx_adhd),
                ("Dep ADHD dev", "Depression", "ADHD", self.dep_adhd)
            ]
            
    def final_table(self, cycle):
        """Final table formatting
        Args:
            cycle (DataFrame): final cycle in fitting
        Returns:
            DataFrame: final table
        """
        rows = []
            
        for anxiety, depression in zip(self.m_anx, self.m_dep):
            cycle_row = self.cycle.get_cycle_row(anxiety, depression, cycle)
            for adhd in [0, 1]:
                rows.append(
                    {
                        "Anxiety": anxiety,
                        "Depression": depression,
                        "ADHD": adhd,
                        "Total": cycle_row[f"ADHD: {adhd}"]
                    }
                )
        return pd.DataFrame(rows)
            
    def save_iterations(self, deviations, cycle_3):
        """Save iterations and create final table
        Args:
            deviations (list): deviations of each cycle fitting
            cycle_3 (DataFrame): final fitted cycle
        """
        self.dev = pd.concat(deviations)
        self.final_ipf = self.final_table(cycle_3)
    
    def ipf_iterations(self, threshold=1e-5, max_iterations=100):
        """Runs ipf iterations until deviation threshold is met"""
        current_table = self.ipf_table.copy()
        deviations = []
        
        for iteration in range(1, max_iterations + 1):
            f_anx_dep = self.factor.calculate_factor("Anxiety", "Depression", current_table, self.anx_dep)
            cycle_1 = self.cycle.first_cycle(current_table, f_anx_dep)
            f_anx_adhd = self.factor.calculate_factor("Anxiety", "ADHD", cycle_1, self.anx_adhd)
            cycle_2 = self.cycle.second_cycle(cycle_1, f_anx_adhd)
            f_dep_adhd = self.factor.calculate_factor("Depression", "ADHD", cycle_2, self.dep_adhd)
            cycle_3 = self.cycle.third_cycle(cycle_2, f_dep_adhd)
            
            iteration_deviations = self.dev.calculate_deviations(iteration, cycle_3, self.pairwise(), self.factor)
            deviations.append(iteration_deviations)
            self.cycle.store_cycles(cycle_1, cycle_2, cycle_3)
            
            current_table = cycle_3.copy()
            
            if iteration_deviations.le(threshold).all().all():
                break
        
        self.save_iterations(deviations, cycle_3)
        
