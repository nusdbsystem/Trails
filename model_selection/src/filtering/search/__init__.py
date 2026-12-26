"""The search strategies of the filtering phase: which model is scored next.

    controller.py        SampleController: asks a strategy for the next model, takes its score, keeps the ranking
    base.py              Sampler: the interface of a strategy
    regularized_ea.py    regularized evolution, the strategy of TRAILS (Section 3.3 of the paper)
    sequence.py          every model of the search space, one after the other
    random_search.py     random models without repetition
"""
