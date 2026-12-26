"""What all models of the MLP space of one dataset share."""
from src.search_space.base.model_params import ModelMacroCfg


class MlpMacroCfg(ModelMacroCfg):

    def __init__(self, nfield: int, nfeat: int, nemb: int,
                 num_layers: int,
                 num_labels: int,
                 layer_choices: list):
        """
        :param nfield: number of columns of a row
        :param nfeat: number of distinct feature ids of the dataset
        :param nemb: size of the embedding of a feature
        :param num_layers: number of hidden layers
        :param num_labels: number of outputs
        :param layer_choices: the sizes a hidden layer can take
        """
        super().__init__(num_labels)

        self.nfield = nfield
        self.nfeat = nfeat
        self.nemb = nemb
        self.layer_choices = layer_choices
        self.num_layers = num_layers
