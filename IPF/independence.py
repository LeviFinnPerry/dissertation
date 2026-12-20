import pandas as pd
from inputs import InputIPF

class Independence:
    def __init__(self, p_conds):
        """Calculates independence table
        Args:
            p_conds (dict): Population proportions for each conditions
        """
        self.p_conds = p_conds
        self.t_ind = self.base_table()
        
    def base_values(self):
        """Calculates each probability for the independence table
        Returns:
            list: each probability in order
        """
        return [
            (1 - self.p_conds["p_anx"]["value"]) * (1 - self.p_conds["p_dep"]["value"]) * (1 - self.p_conds["p_adhd"]["value"]),
            (1 - self.p_conds["p_anx"]["value"]) * (1 - self.p_conds["p_dep"]["value"]) * self.p_conds["p_adhd"]["value"],
            (1 - self.p_conds["p_anx"]["value"]) * self.p_conds["p_dep"]["value"] * (1 - self.p_conds["p_adhd"]["value"]),
            (1 - self.p_conds["p_anx"]["value"]) * self.p_conds["p_dep"]["value"] * self.p_conds["p_adhd"]["value"],
            self.p_conds["p_anx"]["value"] * (1 - self.p_conds["p_dep"]["value"]) * (1 - self.p_conds["p_adhd"]["value"]),
            self.p_conds["p_anx"]["value"] * (1 - self.p_conds["p_dep"]["value"]) * self.p_conds["p_adhd"]["value"],
            self.p_conds["p_anx"]["value"] * self.p_conds["p_dep"]["value"] * (1 - self.p_conds["p_adhd"]["value"]),
            self.p_conds["p_anx"]["value"] * self.p_conds["p_dep"]["value"] * self.p_conds["p_adhd"]["value"],
        ]
        
    def base_table(self):
        """Calculates condition estimates for each of the 8 combinations assuming independence
        Returns:
            DataFrame: Estimate proportion of each condition combination
        """
        return pd.DataFrame(
            {
                "Anxiety": [
                    0, 0, 0, 0, 1, 1, 1, 1
                ],
                "Depression": [
                    0, 0, 1, 1, 0, 0, 1, 1
                ],
                "ADHD": [
                    0, 1, 0, 1, 0, 1, 0, 1
                ],
                "Total": self.base_values()
            }
        )