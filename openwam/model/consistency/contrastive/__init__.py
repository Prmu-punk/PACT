"""Weighted contrastive FDM/IDM teacher, independent of the legacy MSE teacher."""
from .model import ContrastiveTeacher, TeacherConfig
from .objective import DistanceWeights, distance_weight, objective, select_candidates, weighted_nce

__all__ = ["ContrastiveTeacher", "TeacherConfig", "DistanceWeights", "distance_weight",
           "objective", "select_candidates", "weighted_nce"]
