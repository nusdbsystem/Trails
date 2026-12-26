"""Names shared by the whole engine."""


class CommonVars:
    # the training-free metrics (src/filtering/metrics)
    GRAD_NORM = "grad_norm"
    GRAD_PLAIN = "grad_plain"
    NAS_WOT = "nas_wot"
    NTK_CONDNUM = "ntk_cond_num"
    NTK_TRACE = "ntk_trace"
    NTK_TRACE_APPROX = "ntk_trace_approx"
    PRUNE_FISHER = "fisher"
    PRUNE_GRASP = "grasp"
    PRUNE_SNIP = "snip"
    PRUNE_SYNFLOW = "synflow"
    WEIGHT_NORM = "weight_norm"
    KNAS = "knas"

    # JacFlow, the metric of TRAILS: SynFlow and NASWOT combined (src/filtering/jacflow.py)
    JACFLOW = "jacflow"

    # every metric above except JacFlow, each computed for the model
    ALL_EVALUATOR = "all_matrix"


class Config:
    # search spaces
    MLPSP = "mlp_sp"
    NB101 = "nasbench101"
    NB201 = "nasbench201"

    # image datasets
    c10 = "cifar10"
    c100 = "cifar100"
    imgNet = "ImageNet16-120"

    # tabular datasets
    Frappe = "frappe"
    Criteo = "criteo"
    UCIDataset = "uci_diabetes"

    # refinement algorithms (src/refinement)
    SUCCHALF = "SUCCHALF"
    SUCCREJCT = "SUCCREJCT"
    UNIFORM = "UNIFORM"
