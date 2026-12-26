"""What all models of NAS-Bench-201 share."""
from src.search_space.base.model_params import ModelMacroCfg


class NB201MacroCfg(ModelMacroCfg):

    def __init__(self, init_channels, init_b_type, init_w_type, max_nodes, num_labels):
        """
        :param init_channels: channels of the first cell
        :param init_b_type, init_w_type: how biases and weights are initialised (weight_initializers.py)
        :param max_nodes: nodes of a cell
        :param num_labels: number of classes
        """
        super().__init__(num_labels)
        self.init_channels = init_channels
        self.init_b_type = init_b_type
        self.init_w_type = init_w_type
        self.max_nodes = max_nodes
