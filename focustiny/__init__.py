"""FocusTiny: Synthetic-Degradation-Aware, Pure-Integer Subject & Eye Detection."""
from .evaluation import (
    iou_xyxy,
    compute_face_metrics_v2,
    compute_multiclass_metrics_v2,
    compute_fppi,
    compute_independent_eye_nme,
    eval_eye_visibility_split,
    aggregate_seed_dicts,
)

__version__ = "1.0.0"
__authors__ = ["Zhichen Zheng <zhichen@zenkit.ai>", "Weiyang Wang <weiyang@zenkit.ai>"]
