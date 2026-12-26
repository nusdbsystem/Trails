"""The training-free metrics of the filtering phase (Table 2 of the paper).

Each metric is one file: its header names the paper it comes from, the implementation it follows and the steps
of the computation. `METRICS` maps the name of a metric (src/common/constant.py) to the object that computes
it. JacFlow, the metric that TRAILS uses, combines two of them, SynFlow and NASWOT: see src/filtering/jacflow.py.

    score, seconds = METRICS[CommonVars.NAS_WOT].score_timed(arch=model, device="cpu", space_name=...,
                                                             batch_data=batch, batch_labels=labels)
"""
from src.common.constant import CommonVars
from src.filtering.metrics.fisher import Fisher
from src.filtering.metrics.grad_norm import GradNorm
from src.filtering.metrics.grad_plain import GradPlain
from src.filtering.metrics.grasp import GraSP
from src.filtering.metrics.knas import KNAS
from src.filtering.metrics.naswot import NASWOT
from src.filtering.metrics.ntk_cond_num import NTKCondNum
from src.filtering.metrics.ntk_trace import NTKTrace
from src.filtering.metrics.ntk_trace_approx import NTKTraceApprox
from src.filtering.metrics.snip import SNIP
from src.filtering.metrics.synflow import SynFlow
from src.filtering.metrics.weight_norm import WeightNorm

# The order is the order in which "all_matrix" computes the metrics of a model.
METRICS = {
    # gradients of the loss
    CommonVars.GRAD_NORM: GradNorm(),
    CommonVars.GRAD_PLAIN: GradPlain(),

    # activation patterns
    CommonVars.NAS_WOT: NASWOT(),

    # neural tangent kernel
    CommonVars.NTK_CONDNUM: NTKCondNum(),
    CommonVars.NTK_TRACE: NTKTrace(),
    CommonVars.NTK_TRACE_APPROX: NTKTraceApprox(),

    # pruning criteria
    CommonVars.PRUNE_FISHER: Fisher(),
    CommonVars.PRUNE_GRASP: GraSP(),
    CommonVars.PRUNE_SNIP: SNIP(),
    CommonVars.PRUNE_SYNFLOW: SynFlow(),

    # weights only
    CommonVars.WEIGHT_NORM: WeightNorm(),

    # gradient kernel
    CommonVars.KNAS: KNAS(),
}
