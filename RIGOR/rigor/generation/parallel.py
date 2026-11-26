"""Schedule one decoding job at a time on each GPU replica."""

import multiprocessing as mp
import signal
import traceback
from multiprocessing.connection import wait

import torch

from .generate import generate_row, load_generator, write_jsonl


def _worker(connection, args, generator_cls, device):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        torch.set_num_threads(1)
        torch.cuda.set_device(device)
        generator = load_generator(args, generator_cls, device=device)
        connection.send(("ready", None))
        while (job := connection.recv()) is not None:
            connection.send(("result", generate_row(generator, args, *job)))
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
                if kind == "ready":
                    ready += 1
                    progress.set_postfix_str(f"GPUs ready: {ready}/{worker_count}")
                else:
                    write_jsonl(args.output, payload)
                    completed += 1
                    progress.update(1)

                job = next(jobs, None)
                connection.send(job)
                if job is None:
                    active.remove(connection)
    finally:
        for process, _ in workers.values():
            if completed != progress.total and process.is_alive():
                process.terminate()
        for connection, (process, _) in workers.items():
            connection.close()
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join()
