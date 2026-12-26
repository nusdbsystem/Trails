"""The refinement phase: the K models that the filtering phase kept are trained, and the best one is selected.

    succhalf.py      successive halving, the algorithm of TRAILS
    succreject.py    successive rejects, for comparison
    uniform.py       uniform allocation, for comparison
    base.py          what the three share
    evaluator.py     the performance of one model after some epochs: trained or looked up in the benchmark
    trainer.py       training a tabular model
"""
