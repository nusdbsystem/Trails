"""What all models of NAS-Bench-101 share."""
from src.search_space.base.model_params import ModelMacroCfg


class NB101MacroCfg(ModelMacroCfg):

    def __init__(self, init_channels, num_stacks, num_modules_per_stack, num_labels):
        """
        :param init_channels: channels after the first convolution
        :param num_stacks: stacks of cells
        :param num_modules_per_stack: cells in a stack
        :param num_labels: number of classes
        """
        super().__init__(num_labels)
        self.init_channels = init_channels
        self.num_stacks = num_stacks
        self.num_modules_per_stack = num_modules_per_stack
