"""Motion-semantic propagation and asymmetric co-adaptation."""
from mosem_vad.ms_asymlasp import (
    MSAsymLASPModel,
    NormalWhitenedPriorGate,
    OOFCRGFusion,
    OnlineCausalMSAsymLASP,
    apply_ms_ftap,
    build_inner_group_folds,
    causal_denoise_1d,
    fit_asym_mil_fp64,
    ms_bilateral_affinity,
    rel_motion_surge,
)
from mosem_vad.s_simple import (
    LayerScore,
    between_video_variance_fraction,
    compute_s_simple_scores,
    top25_pool,
)

__version__ = "2.0.0"
