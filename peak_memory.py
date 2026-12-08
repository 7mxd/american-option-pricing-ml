"""
Peak memory of one block of code, for notebooks that fit several models.

The notebooks (onedim_gss, ftt_als, multidim_gss) read
resource.getrusage(...).ru_maxrss, which fetches the highest memory of the 
whole process since it started. That cannot tell two models in the same 
notebook apart, so this helper samples the process's current memory (RSS) in a 
background thread while the block runs, and keeps the largest value.

Usage:
    with PeakMemory() as mem:
        model.fit(X, y)
    print(mem.peak_gb)

RSS still includes whatever the process already held before the block (the data,
earlier models), so `del` old models and call gc.collect() first. It does not
include memory used on the Apple GPU (MPS).
"""

import threading
import psutil

class PeakMemory:
    def __init__(self, interval: float=0.05):
        self.interval = interval  # seconds between samples
        self.peak_gb = 0.0
        self._process = psutil.Process()

    def _sample(self) -> None:
        rss_gb = self._process.memory_info().rss / 1e9
        self.peak_gb = max(self.peak_gb, rss_gb)

    def _watch(self) -> None: 
        while not self._stop.is_set():
            self._sample()
            self._stop.wait(self.interval)


    def __enter__(self):
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._watch, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self._stop.set()
        self._thread.join()
        self._sample()  # one last sample at the end of the block
