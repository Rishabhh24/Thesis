"""
Utils package - conditional imports so modules that don't need
TensorFlow/OpenCV can work independently (e.g., report generation).
"""

from utils.incident_logger import IncidentLogger
from utils.visualization import plot_incident_charts

__all__ = ["IncidentLogger", "plot_incident_charts"]

# Heavy-dependency modules are imported where they're actually used,
# not at package level. Import them directly:
#   from utils.data_loader import get_tf_dataset
#   from utils.preprocessing import ImagePreprocessor
#   from utils.visualization import plot_training_history
