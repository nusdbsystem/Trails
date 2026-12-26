"""The two parts of a model's description."""


class ModelMacroCfg:
    """What all models of a search space share; each space adds its own fields."""

    def __init__(self, num_labels: int):
        """
        :param num_labels: number of outputs of a model
        """
        self.num_labels = num_labels


class ModelMicroCfg:
    """What tells one model of a space from another: its layer sizes, or its operations and connections.
    Each space has its own subclass; str() of it is the model encoding."""

    def __init__(self):
        pass
