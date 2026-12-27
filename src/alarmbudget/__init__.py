"""Set a detector's alarm threshold from a false-alarm budget, and check its calibration."""
from .calibration import fit_calibrator, reliability_table
from .threshold import BudgetThreshold, false_alarm_upper_bound

__all__ = ["BudgetThreshold", "false_alarm_upper_bound", "fit_calibrator", "reliability_table"]
__version__ = "0.1.0"
