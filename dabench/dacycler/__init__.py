"""Data Assimilation cyclers"""

from ._dacycler import DACycler
from ._var3d import Var3D
from ._utils import ns_iter_sweep, _spd_inv_sqrt_ns
from ._etkf import ETKF
from ._etkf4d import ETKF4D
from ._letkf import (
    LETKF,
    build_patch_geometry,
    build_patch_geometry_series,
    PatchGeometryProducer,
    )
from ._letkf4d import LETKF4D
from ._var4d_backprop import Var4DBackprop
from ._var4d import Var4D
from ._var4d_operator import Var4DOperator
from ._per_time_h import LinearObsOperator, PerTimeH
from ._var4d_operator_wc import Var4DOperatorWC
from ._var4d_backprop_wc import Var4DBackpropWC
from ._var4d_backprop_mf import Var4DBackpropMF
from ._var4d_backprop_mf_wc import Var4DBackpropMFWC
from ._var4d_gn_subspace import Var4DGaussNewtonSubspace
from ._var4d_weak_utils import build_Q_half, quadratic_cost_wc
from ._var4d_operator_utils import (
    BFactors,
    build_B_half,
    extract_B_factors,
    finalize_lowrank_factors,
    pcg_lanczos_solve,
    quadratic_cost,
    window_tlm_rollout,
    )
from ._bred_vectors import (
    breed_vectors,
    bred_vectors_to_B_factors,
    build_bred_clim_B,
    )
from ._ensemble_cov import (
    EnsCovAccumulator,
    save_ens_cov_factors,
    load_ens_cov_b_half,
    localize_lowrank_factors,
    )

__all__ = [
    'DACycler',
    'Var3D',
    'ns_iter_sweep',
    'ETKF',
    'ETKF4D',
    'LETKF',
    'LETKF4D',
    'build_patch_geometry',
    'build_patch_geometry_series',
    'PatchGeometryProducer',
    'Var4DBackprop',
    'Var4D',
    'Var4DOperator',
    'LinearObsOperator',
    'PerTimeH',
    'Var4DOperatorWC',
    'Var4DBackpropWC',
    'Var4DBackpropMF',
    'Var4DBackpropMFWC',
    'Var4DGaussNewtonSubspace',
    'build_Q_half',
    'quadratic_cost_wc',
    'BFactors',
    'build_B_half',
    'extract_B_factors',
    'finalize_lowrank_factors',
    'pcg_lanczos_solve',
    'quadratic_cost',
    'window_tlm_rollout',
    'breed_vectors',
    'bred_vectors_to_B_factors',
    'build_bred_clim_B',
    'EnsCovAccumulator',
    'save_ens_cov_factors',
    'load_ens_cov_b_half',
    'localize_lowrank_factors',
    ]
