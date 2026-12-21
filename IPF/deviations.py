import pandas as pd

class Deviations:   
    def deviations(self, estimates, goals):
        """Finds the maximum absolute difference between the estimates and goals
        Args:
            estimates (list): Population proportion estimates
            goals (list): Pairwise table values
        Returns:
            list: deviations
        """
        return max(
            abs(estimate - goal)
            for estimate, goal in zip(estimates, goals)
        )
    
    def calculate_deviations(self, iteration, cycle, t_pairwise, factor):
        """Calculates the deviations for each pairwise table
        Args:
            iteration (int): iteration number
            cycle (DataFrame): current estimate
            t_pairwise (list): Pairwise table values
            factor (Class): Factors class to calculate estimates and goals
        Returns:
            DataFrame: devations for the iteration
        """
        deviations = {}
        
        for name, j_label, jj_label, t_pair in t_pairwise:
            estimates = factor.estimates(j_label, jj_label, cycle)
            goals = factor.goals(j_label, jj_label, t_pair)
            deviations[name] = self.deviations(estimates, goals)
        
        return pd.DataFrame([deviations], index=[f"Iteration: {iteration}"])