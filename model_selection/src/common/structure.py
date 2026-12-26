"""What the filtering phase hands to its evaluator for one model."""


class ModelAcquireData:

    def __init__(self, model_id: str, model_encoding: str, spi_seconds: float = None, spi_mini_batch=None,
                 batch_size: int = 32):
        """
        :param model_id: id of the model in its search space
        :param model_encoding: the architecture as text, enough to build the model
        :param batch_size: rows of the mini-batch the model is scored on
        :param spi_mini_batch: inside the database only: the rows, already read by the extension, as an array
                               [row, 1 + 2 * columns] of label, then feature id and value of every column
        :param spi_seconds: inside the database only: the seconds reading these rows took
        """
        self.model_id = model_id
        self.model_encoding = model_encoding
        self.spi_seconds = spi_seconds
        self.spi_mini_batch = spi_mini_batch
        self.batch_size = batch_size
