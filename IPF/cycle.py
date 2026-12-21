import pandas as pd

class Cycles:
    def __init__(self):
        """Initialises storing cycle histories"""
        self.cycle_1_history = []
        self.cycle_2_history = []
        self.cycle_3_history = []
    
    def select_cycle(self, cycle, i, j):
        """Selects a cell from the cycle dataframe
        Args:
            cycle (DataFrame): current cycle
            i (int): row index
            j (int): column index
        Returns:
            float: value at point in cycle
        """
        return cycle.iloc[i, j]
    
    def select_factor(self, f_table, i):
        """Selects corresponding factor calculated
        Args:
            f_table (DataFrame): factor table
            i (int): row index
        Returns:
            int: factor
        """
        return f_table["Factor"][i]
    
    def update_totals(self, cycle):
        """Updates the totals based on other values
        Args:
            cycle (DataFrame): current cycle
        Returns:
            DataFrame: updated cycle
        """
        for i in range(4):
            self.select_cycle(cycle, i, 4) = self.select_cycle(cycle, i, 2) + self.select_cycle(cycle, i, 3) 
        return cycle
    
    def first_cycle(self, ipf_table, f_anx_dep):
        """First cycle in ipf
        Args:
            ipf_table (DataFrame): current IPF table
            f_anx_dep (DataFrame): factors for pairwise anxiety and depression
        Returns:
            DataFrame: first cycle
        """
        first_cycle = ipf_table.copy()
        
        for i in range(4):
            self.select_cycle(first_cycle, i, 2) *= self.select_factor(f_anx_dep, i)
            self.select_cycle(first_cycle, i, 3) *= self.select_factor(f_anx_dep, i)
        
        first_cycle = self.update_totals(first_cycle)
        return first_cycle
    
    def second_cycle(self, first_cycle, f_anx_adhd):
        """Second cycle in ipf
        Args:
            ipf_table (DataFrame): current IPF table
            f_anx_adhd (DataFrame): factors for pairwise anxiety and ADHD
        Returns:
            DataFrame: second cycle
        """
        second_cycle = first_cycle.copy()
        
        for i, j in zip(range(4), [0, 0, 2, 2]):
            self.select_cycle(second_cycle, i, 2) *= self.select_factor(f_anx_adhd, j)
            self.select_cycle(second_cycle, i, 3) *= self.select_factor(f_anx_adhd, j + 1)
        
        second_cycle = self.update_totals(second_cycle)
        return second_cycle
            
    
    def third_cycle(self, second_cycle, f_dep_adhd):
        """Third cycle in ipf
        Args:
            ipf_table (DataFrame): current IPF table
            f_dep_adhd (DataFrame): factors for pairwise depression and ADHD
        Returns:
            DataFrame: third cycle
        """
        third_cycle = second_cycle.copy()
        
        for i, j in zip(range(4), [0, 2, 0, 2]):
            self.select_cycle(third_cycle, i, 2) *= self.select_factor(f_dep_adhd, j)
            self.select_cycle(third_cycle, i, 2) *= self.select_factor(f_dep_adhd, j + 1)
        
        third_cycle = self.update_totals(third_cycle)
        return third_cycle
    
    def get_cycle_row(self, m_anx, m_dep, cycle):
        """Gets cycle row given anxiety and depression matrix
        Args:
            m_anx (list): anxiety presence/absence
            m_dep (list): depression presence/absence
            cycle (DataFrame): current cycle
        Returns:
            int: value for cell in cycle
        """
        return cycle[
            (cycle["Anxiety"] == m_anx) &
            (cycle["Depression"] == m_dep)
        ].iloc[0]
    
    def store_cycles(self, cycle_1, cycle_2, cycle_3):
        """Stores the cycle history after each iteration
        Args:
            cycle_1 (DataFrame): first cycle result
            cycle_2 (DataFrame): second cycle result
            cycle_3 (DataFrame): third cycle result
        """
        self.cycle_1_history.append(cycle_1)
        self.cycle_2_history.append(cycle_2)
        self.cycle_3_history.append(cycle_3)

    
    
    