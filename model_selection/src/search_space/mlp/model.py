"""The models of the MLP search space: an embedding layer followed by a multi-layer perceptron."""
import torch
import torch.nn as nn


class Embedding(nn.Module):
    """One vector per feature id, scaled by the value of the feature."""

    def __init__(self, nfeat: int, nemb: int):
        super().__init__()
        self.embedding = nn.Embedding(nfeat, nemb)
        nn.init.xavier_uniform_(self.embedding.weight)

    def forward(self, x: dict) -> torch.Tensor:
        """
        :param x: {'id': LongTensor B*F, 'value': FloatTensor B*F}; B rows, F columns
        :return: embeddings, B*F*E
        """
        emb = self.embedding(x['id'])  # B*F*E
        return emb * x['value'].unsqueeze(2)  # B*F*E


class MLP(nn.Module):

    def __init__(self, ninput: int, hidden_layer_list: list, dropout_rate: float, noutput: int, use_bn: bool,
                 init_method: str = 'he'):
        """
        :param ninput: size of the input
        :param hidden_layer_list: the number of neurons of each hidden layer
        :param dropout_rate: dropout after each hidden layer
        :param noutput: number of outputs (labels)
        :param use_bn: batch normalization after each hidden layer
        :param init_method: how the weights of the linear layers are initialized: 'he', 'xavier' or 'lecun'
        """
        super().__init__()
        layers = list()
        for layer_size in hidden_layer_list:
            layers.append(nn.Linear(ninput, layer_size))
            if use_bn:
                layers.append(nn.BatchNorm1d(layer_size))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(p=dropout_rate))
            ninput = layer_size
        layers.append(nn.Linear(ninput, noutput))
        self.mlp = nn.Sequential(*layers)

        self._initialize_weights(init_method)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        :param x: FloatTensor B*ninput
        :return: FloatTensor B*noutput
        """
        return self.mlp(x)

    def _initialize_weights(self, method: str = 'he') -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                if method == 'lecun':
                    nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='linear')
                elif method == 'xavier':
                    nn.init.xavier_uniform_(m.weight)
                elif method == 'he':
                    nn.init.kaiming_uniform_(m.weight)


class DNNModel(torch.nn.Module):
    """
    A model of the MLP search space. The embedding layer is not built with the model: call init_embedding
    first. The filtering phase shares one embedding among the models it scores, because building it is the
    slow part of building a model.
    """

    def __init__(self, nfield: int, nfeat: int, nemb: int,
                 hidden_layer_list: list, dropout_rate: float,
                 noutput: int, use_bn: bool = True, init_method: str = 'he'):
        """
        :param nfield: number of columns of the dataset
        :param nfeat: number of distinct feature ids
        :param nemb: size of the embedding of a feature
        :param hidden_layer_list, dropout_rate, noutput, use_bn, init_method: see MLP
        """
        super().__init__()
        self.nfeat = nfeat
        self.nemb = nemb
        self.embedding = None
        self.mlp_ninput = nfield * nemb
        self.mlp = MLP(self.mlp_ninput, hidden_layer_list, dropout_rate, noutput, use_bn, init_method)
        self.hidden_layer_list = hidden_layer_list

    def init_embedding(self, cached_embedding: Embedding = None, requires_grad: bool = False) -> None:
        """
        Give the model its embedding layer, unless it has one.
        :param cached_embedding: an embedding layer to share; None builds a new one
        :param requires_grad: False for scoring, where the embedding takes no gradients; True for training
        """
        if self.embedding is None:
            if cached_embedding is None:
                self.embedding = Embedding(self.nfeat, self.nemb)
            else:
                self.embedding = cached_embedding

        if not requires_grad:
            for param in self.embedding.parameters():
                param.requires_grad = False

    def generate_all_ones_embedding(self, batch_size: int = 1) -> torch.Tensor:
        """An input of all ones for forward_wo_embedding (what SynFlow takes), batch_size * (nfield * nemb)."""
        return torch.ones(batch_size, self.mlp_ninput).double()

    def forward_wo_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """
        The model without its embedding layer.
        :param x: what the embedding layer would give, flattened: B*(nfield * nemb)
        :return: B*noutput
        """
        y = self.mlp(x)
        return y.squeeze(1)

    def forward(self, x: dict) -> torch.Tensor:
        """
        :param x: {'id': LongTensor B*F, 'value': FloatTensor B*F}
        :return: B*noutput
        """
        x_emb = self.embedding(x)  # B*F*E
        y = self.mlp(x_emb.view(-1, self.mlp_ninput))
        return y.squeeze(1)
