"""Schedule one decoding batch at a time on each GPU replica."""

import multiprocessing as mp
import signal
import traceback
from itertools import islice
from multiprocessing.connection import wait

import torch

from .generate import generate_rows, load_generator, write_jsonl


def _worker(connection, args, generator_cls, device):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        torch.set_num_threads(1)
        torch.cuda.set_device(device)
        generator = load_generator(args, generator_cls, device=device)
        connection.send(("ready", None))
        while (batch := connection.recv()) is not None:
            connection.send(("result", generate_rows(generator, args, batch)))
    except Exception:
        try:
            connection.send(("error", traceback.format_exc()))
        except OSError:
            pass
    finally:
        connection.close()


def generate_parallel(args, generator_cls, jobs, worker_count, progress):
    context = mp.get_context("spawn")
    workers = {}
    ready = 0
    completed = 0
    remaining = pending = progress.total - progress.n
    progress.set_postfix_str(f"GPUs ready: 0/{worker_count}")
    try:
        for index in range(worker_count):
            device = f"cuda:{index}"
            parent, child = context.Pipe()
            process = context.Process(target=_worker, args=(child, args, generator_cls, device))
            try:
                process.start()
            except BaseException:
                parent.close()
                raise
            finally:
                child.close()
            workers[parent] = (process, device)

        active = set(workers)
        while active:
            for connection in wait(active):
                _, device = workers[connection]
                try:
                    kind, payload = connection.recv()
                except (EOFError, OSError) as exc:
                    raise RuntimeError(f"Worker on {device} exited unexpectedly.") from exc
                if kind == "error":
                    raise RuntimeError(f"Worker on {device} failed:\n{payload}")
                capacity = args.batch_size
                if kind == "ready":
                    ready += 1
                    progress.set_postfix_str(f"GPUs ready: {ready}/{worker_count}")
                    starting = worker_count - ready + 1
                    capacity = min(capacity, (pending + starting - 1) // starting)
                else:
                    for row in payload:
                        write_jsonl(args.output, row)
                        completed += 1
                        progress.update(1)
                    # Leave initial work for replicas that are still loading.
                    capacity = min(capacity, max(0, pending - args.batch_size * (worker_count - ready)))

                batch = list(islice(jobs, capacity))
                pending -= len(batch)
                connection.send(batch or None)
                if not batch:
                    active.remove(connection)
    finally:
        for process, _ in workers.values():
            if completed != remaining and process.is_alive():
                process.terminate()
        for connection, (process, _) in workers.items():
            connection.close()
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join()
