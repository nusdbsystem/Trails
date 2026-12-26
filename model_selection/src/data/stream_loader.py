"""The data loader of the refinement service: it reads the rows of a table through the cache service."""
import queue
import threading
import requests
import time
import torch
from src.logger import logger


class StreamingDataLoader:
    """
    Mini-batches of a database table, fetched from the cache service (cache_service/cache_service.py) by a
    thread that keeps up to 10 of them ready. Iterating gives {'id', 'value', 'y'} tensors. A training loader
    never ends (the trainer stops after its iterations per epoch); a validation loader ends with the table.
    Call stop() when done.
    """

    def __init__(self, cache_svc_url, table_name, name_space):
        self.last_fetch_time = 0
        self.table_name = table_name
        # train, valid, test
        self.name_space = name_space
        self.end_signal = "end_position"
        self.cache_svc_url = cache_svc_url
        self.data_queue = queue.Queue(maxsize=10)
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self.fetch_data, daemon=True)
        self.thread.start()

    def fetch_data(self):
        while not self.stop_event.is_set():
            response = requests.get(
                f'{self.cache_svc_url}/',
                params={
                    'table_name': self.table_name,
                    'name_space': self.name_space})

            if response.status_code == 200:
                batch = response.json()

                if batch == self.end_signal:
                    if self.name_space == "valid":
                        # the validation table has been read to its end
                        logger.info("[StreamingDataLoader]: last iteration in valid is meet!")
                        self.data_queue.put({self.end_signal: True})
                    else:
                        # training goes on: the cache service starts the table again
                        continue
                else:
                    id_tensor = torch.LongTensor(batch['id'])
                    value_tensor = torch.FloatTensor(batch['value'])
                    y_tensor = torch.FloatTensor(batch['y'])
                    data_tensor = {'id': id_tensor, 'value': value_tensor, 'y': y_tensor}
                    self.data_queue.put(data_tensor)
            else:
                print(response.json())
                time.sleep(5)

    def __iter__(self):
        return self

    def __next__(self):
        print("compute time = ", time.time() - self.last_fetch_time)
        self.last_fetch_time = time.time()
        if self.data_queue.empty() and not self.thread.is_alive():
            raise StopIteration
        else:
            data = self.data_queue.get(block=True)
            if self.end_signal in data:
                raise StopIteration
            else:
                return data

    def __len__(self):
        return self.data_queue.qsize()

    def stop(self):
        self.stop_event.set()
        # the fetching thread may be waiting for room in the queue: take batches out until it has ended
        while self.thread.is_alive():
            try:
                self.data_queue.get(timeout=0.1)
            except queue.Empty:
                pass
