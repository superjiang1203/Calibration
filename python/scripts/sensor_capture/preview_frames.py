"""Bounded, latest-frame acquisition for the interactive single-camera preview."""

import time
from collections import deque
from contextlib import contextmanager
from threading import Condition, Event, Lock, Thread


def update_rate(arrivals, stamp):
    arrivals.append(stamp)
    while arrivals[0] < stamp - 2:
        arrivals.popleft()
    span = arrivals[-1] - arrivals[0]
    return (len(arrivals) - 1) / span if span > 0 else None


class PreviewFrames:
    def __init__(self, adapter, timeout_ms):
        self.adapter = adapter
        self.timeout_ms = timeout_ms
        self.ready = Condition()
        self.stop = Event()
        self.paused = Event()
        self.device_lock = Lock()
        self.latest = None
        self.error = None
        self.worker = Thread(target=self._read, name="preview-camera")
        self.worker.start()

    def _read(self):
        arrivals = deque()
        sequence = 0
        try:
            while not self.stop.is_set():
                with self.ready:
                    self.ready.wait_for(lambda: not self.paused.is_set() or self.stop.is_set())
                if self.stop.is_set():
                    break
                with self.device_lock:
                    if self.paused.is_set() or self.stop.is_set():
                        continue
                    image = self.adapter.read(self.timeout_ms)
                if image is None:
                    arrivals.clear()
                    self.stop.wait(0.005)
                    continue
                received = time.monotonic()
                sequence += 1
                fps = update_rate(arrivals, received)
                with self.ready:
                    self.latest = (sequence, image, received, fps)
                    self.ready.notify()
        except Exception as error:
            with self.ready:
                self.error = error
                self.ready.notify()

    @contextmanager
    def device(self):
        """Serialize feature and metadata access with reads."""
        self.paused.set()
        try:
            with self.device_lock:
                yield
        finally:
            self.paused.clear()
            with self.ready:
                self.ready.notify()

    def take(self, after):
        with self.ready:
            self.ready.wait_for(lambda: self.error is not None or
                                (self.latest is not None and self.latest[0] != after), 0.05)
            if self.error is not None:
                raise self.error
            if self.latest is not None and self.latest[0] != after:
                return self.latest
            return None

    def close(self):
        self.stop.set()
        with self.ready:
            self.ready.notify()
        self.worker.join()
