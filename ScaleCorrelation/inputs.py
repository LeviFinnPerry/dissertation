import pandas as pd
import numpy as np

class InputSC:
    SCALE_ORDER = {"GAD-7":0, "PHQ-9":1, "ASRS-5":2}

    SCALES = {
        "PHQ-9": {
            "cutoff": ">=10",
            "specificity": 0.88,
            "sensitivity": 0.88,
            "sen_ci_low": None, "sen_ci_high": None,
            "spe_ci_low": None, "spe_ci_high": None,
            "n_pos": 41, "n_neg": 539,
            "tp": None, "fn": None, "tn": None, "fp": None,
        },
        "GAD-7": {
            "cutoff": ">=8",
            "specificity": 0.84,
            "sensitivity": 0.83,
            "n_pos": None, "n_neg": None,
            "sen_ci_low": 0.71, "sen_ci_high": 0.91,
            "spe_ci_low": 0.7, "spe_ci_high": 0.92,
            "tp": None, "fn": None, "tn": None, "fp": None,
        },
        "ASRS-5": {
            "cutoff": ">=14",
            "specificity": 0.960,
            "sensitivity": 0.914,
            "sen_ci_low": None, "sen_ci_high": None,
            "spe_ci_low": None, "spe_ci_high": None,
            "n_pos": 95, "n_neg": 242,
            "tp": None, "fn": None, "tn": None, "fp": None,
        }
    }

    COMBINATIONS = np.array([
        (0,0,0), (0,0,1), 
        (0,1,0), (0,1,1),
        (1,0,0), (1,0,1),
        (1,1,0), (1,1,1)
    ])
    
    PAIRS = [(0, 1, 2), (0, 2, 1), (1, 2, 0)]

    def __init__(self, ipf_table:pd.DataFrame):
        """Initialise inputs for screening scale correlation
        Args:
            ipf_table (DataFrame): condition prevalence estimates from IPF
        """
        self.ipf_table = ipf_table
        self.z = 1.96
        self.se, self.sp, self.pi = self.inputs()
        self.rho = {
            (0, 1): 0.81,
            (0, 2): 0.56,
            (1, 2): 0.55
        }
        self.n_rho = 504

    def n_from_ci(self, p, lower, upper):
        """Calculates sample size (n) from confidence interval (CI)
        Args:
            p (float): sensitivity or specificity
            lower (float): lower CI
            upper (float): upper CI
        Returns:
            int: n
        """
        return np.round(p*(1-p)/(((upper-lower)/(self.z*2))**2))

    def ci_from_n(self, p, n):
        """Calculates confidence intervals (CI) for the sensitivity and specificity
           from the condition positive and negative sample size (n) 
        Args:
            p (float): sensitivity or specificity
            n (int): sample size
        Returns:
            float: lower CI
            float: upper CI
        """
        se = np.sqrt(p * (1-p)/n)
        return p-(se*self.z), p+(se*self.z)

    def update_gad7(self):
        """Update the GAD-7 scale CI for sensitivity and specificity"""
        gad7 = self.SCALES["GAD-7"]
        
        gad7["n_pos"] = self.n_from_ci(
            gad7["sensitivity"],
            gad7["sen_ci_low"],
            gad7["sen_ci_high"]
        )
        
        
        gad7["n_neg"] = self.n_from_ci(
            gad7["sensitivity"],
            gad7["spe_ci_low"],
            gad7["spe_ci_high"]
        )
        
        
    def accuracy_counts(self):
        """Calculate the TP, FN, TN, FP rate from sensitivity, 
           specificity and positive and negative sample size.
        """
        for scale in self.SCALES.values():      # Set TP, FN, TN, FP
            scale["tp"] = round(scale["sensitivity"] * scale["n_pos"])
            scale["fn"] = scale["n_pos"] - scale["tp"]
            scale["tn"] = round(scale["specificity"] * scale["n_neg"])
            scale["fp"] = scale["n_neg"] - scale["tn"]
            

    def confidence_intervals(self):
        """Calculates missing confidence intervals for screening scales
        """
        for scale in self.SCALES.values():
            if scale["sen_ci_low"] is None and scale["sen_ci_high"] is None:
                scale["sen_ci_low"], scale["sen_ci_high"] = self.ci_from_n(
                    scale["sensitivity"], scale["n_pos"]
                )
                
            if scale["spe_ci_low"] is None and scale["spe_ci_high"] is None:
                scale["spe_ci_low"], scale["spe_ci_high"] = self.ci_from_n(
                    scale["specificity"], scale["n_pos"]
                )
        

    def scales(self):
        """Complete scales update for missing information
        """
        self.update_gad7()
        self.accuracy_counts()
        self.confidence_intervals()

    def prevalence_estimates(self):
        """Formats prevalence estimates from IPF 
        Returns:
            dict: condition prevalence estimates
        """
        t = self.ipf_table
        
        return {
            (anxiety, depression, adhd): t.loc[
                (t["Anxiety"] == anxiety) &
                (t["Depression"] == depression),
                f"ADHD: {adhd}"
            ].iloc[0]
            for anxiety, depression, adhd in self.COMBINATIONS
        }

    def condition_inputs(self):
        """Retrieves condition inputs for screening scale correlations
        Returns:
            array: sensitivities
            array: specificities
            array: condition prevalences            
        """
        se = np.array([self.SCALES[s]["sensitivity"] for s in self.SCALE_ORDER.keys()])
        sp = np.array([self.SCALES[s]["specificity"] for s in self.SCALE_ORDER.keys()])
        pi = np.array([self.prevalence_estimates().values()])
        return se, sp, pi
        
        
    def inputs(self):
        """Prepare and return all inputs for the next step.
        Returns:
            array: sensitivities
            array: specificities
            array: condition prevalences  
        """
        self.scales()
        self.prevalence_estimates()
        return self.condition_inputs()



