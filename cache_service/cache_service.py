"""
The cache service of TRAILS: it keeps the next batches of a table ready, so that training can start as soon as
the first batch has been read from PostgreSQL, instead of waiting for the whole table (Figure 10(b)).

For every table it serves, a background thread reads the table batch by batch in the order of the column "id",
turns each batch into the lists that the data loaders of TRAILS expect, and keeps up to CACHE_SIZE batches in a
queue. After the last row, the reader gets the string "end_position" once, and the table is read again from its
first row (the next epoch).

The table needs an integer column "id". Of the columns asked for, the first must be the label and every other
one must hold a "feature_id:value" pair; the tables that docker/db.sh loads are like that.

As a service (needs the package sanic):

    python cache_service/cache_service.py          # listens on port 8093, cache_url in [services] of the config file

    import requests
    url = "http://localhost:8093/"
    # once per table: start reading it
    requests.post(url, json={"table_name": "frappe_train", "name_space": "train", "batch_size": 32,
                             "columns": ["label"] + [f"col{i}" for i in range(1, 11)]})
    # then, as often as needed: the next batch
    batch = requests.get(url, params={"table_name": "frappe_train", "name_space": "train"}).json()
    # {"id": [[feature ids of row 1], ...], "value": [[feature values of row 1], ...], "y": [labels]}

In the same process, without HTTP:

    service = CacheService("train", DB_NAME, "frappe_train", columns, batch_size=32)
    batch = service.get()
"""
import logging
import os
import queue
import threading
import time
from typing import List

import psycopg2
from psycopg2 import sql

# the database of TRAILS; the usual PostgreSQL environment variables replace these defaults
USER = os.environ.get("PGUSER", "postgres")
HOST = os.environ.get("PGHOST", "127.0.0.1")
PORT = os.environ.get("PGPORT", "28814")
DB_NAME = os.environ.get("PGDATABASE", "pg_extension")

CACHE_SIZE = 10  # batches kept ready for each table
SERVICE_PORT = 8093
END_OF_TABLE = "end_position"

logger = logging.getLogger("cache_service")


def to_batch(rows: List[tuple]) -> dict:
    """Rows (id, label, "feature_id:value", ...) as {"id": [[feature ids]], "value": [[values]], "y": [labels]}."""
    ids, values, labels = [], [], []
    for row in rows:
        pairs = [field.split(":") for field in row[2:]]
        ids.append([int(feature_id) for feature_id, _ in pairs])
        values.append([float(value) for _, value in pairs])
        labels.append(int(row[1]))
    return {"id": ids, "value": values, "y": labels}


class CacheService:
    """The next batches of one table, read ahead by a background thread."""

    def __init__(self, name_space: str, database: str, table: str, columns: List[str], batch_size: int,
                 max_size: int = CACHE_SIZE):
        """
        name_space: train, valid or test; only shown in the log
        database:   the database of the table
        table:      the table to read
        columns:    the columns to read: the label, then the feature columns
        batch_size: rows of a batch
        max_size:   batches kept ready
        """
        self.name = f"{table} ({name_space})"
        self.database = database
        self.batch_size = batch_size
        # names are quoted by psycopg2, so that a request cannot put SQL of its own into the query
        self.query = sql.SQL("SELECT id, {} FROM {} WHERE id > %s ORDER BY id LIMIT %s").format(
            sql.SQL(", ").join(sql.Identifier(column) for column in columns), sql.Identifier(table))
        self.last_id = -1  # id of the last row read; -1: nothing read yet
        self.queue = queue.Queue(maxsize=max_size)
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self._read_ahead, daemon=True)
        self.thread.start()

    def get(self):
        """The next batch, waiting for it if the queue is empty; END_OF_TABLE after the last row of the table.
        Raises the error that ended the reading, if there was one (for example: no such table)."""
        item = self.queue.get()
        if isinstance(item, Exception):
            self.queue.put(item)  # the thread has ended; later calls get the same error
            raise item
        return item

    def stop(self):
        """Ends the reading. Batches that are in the queue already can still be taken."""
        self.stopped.set()
        self.thread.join()

    def _read_ahead(self):
        conn = None
        while not self.stopped.is_set():
            try:
                if conn is None:
                    conn = psycopg2.connect(database=self.database, user=USER, host=HOST, port=PORT)
                    conn.autocommit = True  # no transaction stays open, so the table is not locked between batches
                begin = time.time()
                item = self._next_batch(conn)
                logger.debug("%s: batch read in %.3f s, %d waiting", self.name, time.time() - begin, self.queue.qsize())
            except psycopg2.OperationalError as error:
                # PostgreSQL cannot be reached: try again, and go on after the last row that was read
                logger.warning("%s: no connection to the database, trying again in 5 s: %s", self.name, error)
                conn = None
                self.stopped.wait(5)
                continue
            except Exception as error:
                # nothing that trying again would repair: whoever asks for the next batch is told
                logger.exception("%s: reading ended", self.name)
                item = error
            self._put(item)
            if isinstance(item, Exception):
                break
        if conn is not None:
            conn.close()

    def _next_batch(self, conn):
        with conn.cursor() as cur:
            cur.execute(self.query, (self.last_id, self.batch_size))
            rows = cur.fetchall()
        if not rows:
            self.last_id = -1  # the next batch is the first of the table again
            return END_OF_TABLE
        self.last_id = rows[-1][0]
        return to_batch(rows)

    def _put(self, item):
        """Waits for a free place in the queue, which is what keeps the thread from reading the whole table."""
        while not self.stopped.is_set():
            try:
                return self.queue.put(item, timeout=1)
            except queue.Full:
                pass


def create_app():
    """The HTTP service: POST / starts the cache of a table, GET / answers its next batch."""
    import asyncio
    from sanic import Sanic, response

    app = Sanic("CacheServiceApp")
    caches = {}  # (table name, name space) -> CacheService

    @app.post("/")
    async def start_cache(request):
        """Called by pg_interface.py. json: table_name, name_space (train, valid or test), columns, batch_size."""
        body = request.json or {}
        table, name_space, columns = body.get("table_name"), body.get("name_space"), body.get("columns")
        if not columns:
            return response.json({"error": "No columns specified"}, status=400)
        if name_space not in ("train", "valid", "test"):
            return response.json({"error": f"{name_space} is not correct"}, status=400)
        if not table or not body.get("batch_size"):
            return response.json({"error": "table_name and batch_size are needed"}, status=400)
        if (table, name_space) not in caches:
            caches[table, name_space] = CacheService(name_space, DB_NAME, table, columns, int(body["batch_size"]))
        return response.json("OK")

    @app.get("/")
    async def next_batch(request):
        """Called by the data loaders of src/data. Parameters: table_name, name_space."""
        key = request.args.get("table_name"), request.args.get("name_space")
        if key not in caches:
            return response.json({"error": f"{key[0]}_{key[1]}_cache not start yet"}, status=404)
        try:
            # the wait for a batch happens in another thread, so that the service keeps answering other requests
            batch = await asyncio.get_running_loop().run_in_executor(None, caches[key].get)
        except Exception as error:
            caches.pop(key, None)  # forgotten, so that a new POST can start it again
            return response.json({"error": f"{type(error).__name__}: {error}"}, status=500)
        return response.json(batch)

    return app


if __name__ == "__main__":
    # the lines of this file go to the terminal, like the log of sanic itself
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-8s %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    # one process: the caches live in its memory
    create_app().run(host="0.0.0.0", port=SERVICE_PORT, single_process=True)
