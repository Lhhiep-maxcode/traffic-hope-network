"""Sample physical GPU memory, including allocations made by a vLLM server."""

from threading import Event, Thread


GIB = 2**30


class GpuMemory:
    def __init__(self, gpu_ids, interval_s):
        self.gpu_ids = gpu_ids
        self.interval_s = interval_s

    def __enter__(self):
        try:
            import pynvml
        except ImportError as exc:
            raise ImportError("Install nvidia-ml-py to measure device VRAM.") from exc
        self.nvml = pynvml
        self.nvml.nvmlInit()
        try:
            self.handles = [
                pynvml.nvmlDeviceGetHandleByIndex(int(gpu)) if gpu.isdecimal()
                else pynvml.nvmlDeviceGetHandleByUUID(gpu)
                for gpu in self.gpu_ids
            ]
            self.devices = [
                {"id": gpu, "uuid": pynvml.nvmlDeviceGetUUID(handle),
                 "name": pynvml.nvmlDeviceGetName(handle),
                 "total_gib": pynvml.nvmlDeviceGetMemoryInfo(handle).total / GIB}
                for gpu, handle in zip(self.gpu_ids, self.handles, strict=True)
            ]
            if len({device["uuid"] for device in self.devices}) != len(self.devices):
                raise ValueError("Each physical GPU must appear only once in --gpu-ids.")
        except BaseException:
            self.nvml.nvmlShutdown()
            raise
        return self

    def __exit__(self, *exc):
        self.nvml.nvmlShutdown()

    def read(self):
        return [self.nvml.nvmlDeviceGetMemoryInfo(handle).used for handle in self.handles]

    def observe(self):
        return MemoryWindow(self.read, self.interval_s)


class MemoryWindow:
    def __init__(self, read, interval_s):
        self.read = read
        self.interval_s = interval_s
        self.stop = Event()
        self.error = None

    def __enter__(self):
        self.initial = self.read()
        self.per_gpu = list(self.initial)
        self.total = sum(self.initial)
        self.thread = Thread(target=self._poll, daemon=True)
        self.thread.start()
        return self

    def _record(self):
        usage = self.read()
        self.per_gpu = [max(a, b) for a, b in zip(self.per_gpu, usage, strict=True)]
        self.total = max(self.total, sum(usage))

    def _poll(self):
        try:
            while not self.stop.wait(self.interval_s):
                self._record()
        except Exception as exc:
            self.error = exc

    def __exit__(self, exc_type, *_):
        self.stop.set()
        self.thread.join()
        if exc_type is None:
            if self.error is not None:
                raise RuntimeError("GPU memory sampling failed.") from self.error
            self._record()

    def metrics(self):
        return {
            "pre_sample_vram_gib": sum(self.initial) / GIB,
            "peak_vram_gib": self.total / GIB,
            "peak_vram_above_pre_sample_gib": (self.total - sum(self.initial)) / GIB,
            "peak_vram_per_gpu_gib": [value / GIB for value in self.per_gpu],
        }
