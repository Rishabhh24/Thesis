"""
============================================================
 hardhat_model.py - Hard Hat PPE Detection
============================================================
"""
from models.base_model import SafetyCNN

class HardHatDetector(SafetyCNN):
    def __init__(self):
        super().__init__(model_key="hardhat")


"""
============================================================
 vest_model.py - Safety Vest PPE Detection
============================================================
"""
# This is in a separate conceptual module but kept together for simplicity.
# In production, split into individual files.

class VestDetector(SafetyCNN):
    def __init__(self):
        super().__init__(model_key="vest")


class FallRiskDetector(SafetyCNN):
    def __init__(self):
        super().__init__(model_key="fall_risk")


class MachineryDetector(SafetyCNN):
    def __init__(self):
        super().__init__(model_key="machinery")
