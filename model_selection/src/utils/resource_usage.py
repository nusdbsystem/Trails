"""CPU, memory and GPU use of this process and its children."""
import os
import threading
import time

import gpustat
import psutil

from src.utils.io_tools import write_json


def print_cpu_gpu_usage(interval=1, output_file="path_to_folder", stop_event=None):
    """
    Starts a thread that records the usage every `interval` seconds and writes it to `output_file` (JSON:
    cpu_usage in percent, memory_usage in MB, gpu_usage as (index, utilization, memory used)).
    :return: the event that stops the recording when set, and the thread
    """

    def print_usage():
        print("Starting to print usage")  # Debugging print
        # Get current process
        main_process = psutil.Process(os.getpid())

        # Create an empty dictionary to store metrics
        metrics = {'cpu_usage': [], 'memory_usage': [], 'gpu_usage': []}

        while not stop_event.is_set():
            cpu_percent = 0
            mem_usage_mb = 0
            main_process.cpu_percent()
            for process in main_process.children(recursive=True):  # Include all child processes
                try:
                    cpu_percent += process.cpu_percent()
                    mem_usage_mb += process.memory_info().rss / (1024 ** 2)
                except psutil.NoSuchProcess:
                    # Process does not exist, so add 0 to cpu_percent and mem_usage_mb
                    pass
            cpu_percent += main_process.cpu_percent()
            mem_usage_mb += main_process.memory_info().rss / (1024 ** 2)

            metrics['cpu_usage'].append(cpu_percent)
            metrics['memory_usage'].append(mem_usage_mb)

            try:
                gpu_stats = gpustat.GPUStatCollection.new_query()
                for gpu in gpu_stats:
                    metrics['gpu_usage'].append((gpu.index, gpu.utilization, gpu.memory_used))
            except Exception:
                pass  # no GPU, or it cannot be queried

            # If it's time to write metrics to a file, do so
            if len(metrics['cpu_usage']) % 40 == 0:
                write_json(output_file, metrics)

            time.sleep(interval)

        print("Stop monitering, flust to disk")
        write_json(output_file, metrics)

    stop_event = stop_event or threading.Event()
    thread = threading.Thread(target=print_usage)
    thread.start()
    return stop_event, thread


def print_memory_usage():
    """Prints the CPU use (percent) and the memory use (MB) of this process and its children, now."""
    # Get current process
    main_process = psutil.Process(os.getpid())
    # Create an empty dictionary to store metrics
    metrics = {'cpu_usage': [], 'memory_usage': []}
    cpu_percent = 0
    mem_usage_mb = 0
    main_process.cpu_percent()
    for process in main_process.children(recursive=True):  # Include all child processes
        try:
            cpu_percent += process.cpu_percent()
            mem_usage_mb += process.memory_info().rss / (1024 ** 2)
        except psutil.NoSuchProcess:
            # Process does not exist, so add 0 to cpu_percent and mem_usage_mb
            pass
    cpu_percent += main_process.cpu_percent()
    mem_usage_mb += main_process.memory_info().rss / (1024 ** 2)
    metrics['cpu_usage'].append(cpu_percent)
    metrics['memory_usage'].append(mem_usage_mb)
    print(metrics)
