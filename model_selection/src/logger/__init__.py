"""The logger of the engine. It writes to <log_logger_folder_name>/<log_file_name>, two environment variables
that the entry scripts set before this module is first imported (default: ./logs_default/test.log)."""
import logging
import os

log_logger_folder_name = os.environ.get("log_logger_folder_name") or "logs_default"
os.makedirs(log_logger_folder_name, exist_ok=True)

logger = logging.getLogger(__name__)

log_name = f"{log_logger_folder_name}/" + (os.environ.get("log_file_name") or "test.log")

logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s %(levelname)-8s %(message)s',
                    datefmt='%d %b %Y %H:%M:%S',
                    filename=log_name, filemode='w')
