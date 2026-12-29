"""Model and baseline helpers."""

from src.models.baselines import (
    build_nitrc_feature_matrix,
    make_sklearn_baseline,
    predict_score_matrix,
)
from src.models.deep_baselines import build_nitrc_sequence_matrix, build_torch_model
from src.models.full_stgt import FullSTGTConfig, build_full_stgt
from src.models.graph_construction import build_static_channel_graph
from src.models.simple_stgt import SimpleSTGTConfig, build_simple_stgt
from src.models.hemobasis import (
    HEMOBASIS_ABLATIONS,
    HemoBasis,
    HemoBasisConfig,
    anchor_safe_fusion,
    configure_target_calibration_trainable,
)
from src.models.hemobasis_anchor import (
    HemoBasisAnchorFeatures,
    fit_hemobasis_fixed_fusion_anchor,
    hemobasis_anchor_features,
    predict_hemobasis_fixed_fusion_anchor,
)
from src.models.hemodynamic_basis_tcn import (
    BASIS_SUPERVISED_TCN_MODELS,
    BasisSupervisedTCNConfig,
    HemodynamicBasisSupervisedTCN,
    build_basis_supervised_tcn,
)
from src.models.hemodynamic_phase_canonicalizer import (
    PHASE_CANONICALIZATION_MODELS,
    FixedHRFPhaseCanonicalizer,
    HemodynamicPhaseCanonicalizedEncoder,
    PhaseCanonicalizationConfig,
    build_phase_canonicalized_encoder,
)

__all__ = [
    "FullSTGTConfig",
    "BASIS_SUPERVISED_TCN_MODELS",
    "PHASE_CANONICALIZATION_MODELS",
    "BasisSupervisedTCNConfig",
    "HEMOBASIS_ABLATIONS",
    "HemoBasis",
    "HemoBasisAnchorFeatures",
    "HemoBasisConfig",
    "HemodynamicBasisSupervisedTCN",
    "HemodynamicPhaseCanonicalizedEncoder",
    "FixedHRFPhaseCanonicalizer",
    "PhaseCanonicalizationConfig",
    "SimpleSTGTConfig",
    "build_nitrc_sequence_matrix",
    "build_nitrc_feature_matrix",
    "build_basis_supervised_tcn",
    "build_phase_canonicalized_encoder",
    "build_full_stgt",
    "build_simple_stgt",
    "build_static_channel_graph",
    "build_torch_model",
    "fit_hemobasis_fixed_fusion_anchor",
    "hemobasis_anchor_features",
    "anchor_safe_fusion",
    "configure_target_calibration_trainable",
    "make_sklearn_baseline",
    "predict_score_matrix",
    "predict_hemobasis_fixed_fusion_anchor",
]
from src.models.factorized_laterality_tcn import (
    FACTORIZED_LATERALITY_MODELS,
    FactorizedLateralityTCN,
    FactorizedLateralityTCNConfig,
)

__all__ = [
    "FACTORIZED_LATERALITY_MODELS",
    "FactorizedLateralityTCN",
    "FactorizedLateralityTCNConfig",
]
