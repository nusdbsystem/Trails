"""The coordinator (Section 3.5 of the paper): it splits a time budget between the two phases.

Given the seconds to score one model (t1) and to train one model for one epoch (t2), it chooses
    N    models to score in the filtering phase,
    K    models to keep and train in the refinement phase, with N = K * (N/K ratio),
    U    epochs per model in the first round of successive halving,
so that N * t1 + (the cost of successive halving for K and U) * t2 fits into the budget. Among the plans that
fit, it takes the largest K, and for that K the largest U.

If the budget is too small for a refinement phase with two models, all of it goes to the filtering phase:
K = 1, and the best scored model is the selected one.
"""
from src.common.constant import Config
from src.logger import logger
from src.refinement.succhalf import SuccessiveHalving
from src.search_space.base.space import SpaceWrapper


def first_round_epochs(search_space_ins: SpaceWrapper, dataset: str) -> list:
    """The values U can take: the numbers of epochs for which the search space has training results."""
    if search_space_ins.name == Config.NB101:
        return [4, 12, 36, 108]  # the epochs NAS-Bench-101 stores
    if search_space_ins.name == Config.NB201:
        return list(range(1, 200))
    if search_space_ins.name == Config.MLPSP:
        # the epochs the tables of the tabular benchmark hold
        stored_epochs = {Config.Frappe: 20, Config.Criteo: 10, Config.UCIDataset: 40}
        if dataset not in stored_epochs:
            raise NotImplementedError
        return list(range(1, stored_epochs[dataset]))
    raise NotImplementedError


def schedule(dataset: str, sh: SuccessiveHalving, T_: float, t1_: float, t2_: float, w_: int,
             search_space_ins: SpaceWrapper, N_K_ratio: int, only_filtering: bool = False):
    """
    :param dataset: name of the dataset
    :param sh: the successive halving of the refinement phase, which gives the cost of a schedule
    :param T_: time budget in seconds
    :param t1_: seconds to score one model
    :param t2_: seconds to train one model for one epoch
    :param w_: number of workers (not used: the plan is for one worker)
    :param search_space_ins: the search space
    :param N_K_ratio: N/K
    :param only_filtering: give the whole budget to the filtering phase
    :return: K, U, N, the seconds planned for the filtering phase, the seconds planned for the refinement
             phase, the epochs planned for the refinement phase
    """
    if T_ < 1:
        raise ValueError('Total time budget must be greater than 1 second')

    K_max = int(len(search_space_ins) / N_K_ratio)
    U_options = first_round_epochs(search_space_ins, dataset)
    U_min = U_options[0]

    # the plans that fit into the budget, as (K, U, N); the last one is taken
    history = []

    refinement_needs_at_least = sh.pre_calculate_time_required(K=2, U=U_min)[1] + 2 * N_K_ratio * t1_
    if only_filtering or refinement_needs_at_least > T_:
        # all the time goes to the filtering phase, which scores as many models as fit
        N_only = min(int(T_ / t1_), len(search_space_ins))
        history.extend([(1, U_min, i) for i in range(1, N_only + 1) if i * t1_ <= T_])
        if not history:
            raise ValueError(
                f' [trails] Filtering only, Budget {T_} is too small, it\'s at least >= {t1_} with current worker, '
                f'{t1_}, {t2_}, eta')
    else:
        # both phases: for every K the largest U that fits
        for K_ in range(2, min(int(T_ / t1_), K_max) + 1):
            N_ = K_ * N_K_ratio
            for U in U_options:
                time_used = sh.pre_calculate_time_required(K=K_, U=U)[1] + N_ * t1_
                if time_used > T_:
                    break
                else:
                    history.append((K_, U, N_))
        if not history:
            min_budget_required_both_phase = sh.pre_calculate_time_required(K=1, U=U_min)[1] + N_K_ratio * t1_
            raise ValueError(
                f' [trails] Budget {T_} is too small, it\'s at least >= {min_budget_required_both_phase}'
                f' with current worker, {t1_}, {t2_}, eta')

    best_K, best_U, best_N = history[-1]
    B1_time_used = best_N * t1_
    B2_all_epoch, B2_time_used = sh.pre_calculate_time_required(K=best_K, U=best_U)

    logger.info(
        f'2. [trails] Coordination: budget {T_:g} s -> score N = {best_N} models, train the best K = {best_K} '
        f'(U = {best_U}); planned {B1_time_used + B2_time_used:.2f} s')
    return best_K, best_U, best_N, B1_time_used, B2_time_used, B2_all_epoch
