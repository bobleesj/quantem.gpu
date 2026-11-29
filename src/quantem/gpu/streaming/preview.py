"""Bounded detector queries on the received part of a live ANS acquisition."""

from collections import OrderedDict
import copy
import threading
from dataclasses import replace

import numpy as np

from quantem.gpu.detector import prepare
from quantem.gpu.detector.cuda.dense import CudaKernelCompute
from quantem.gpu.device.cuda_runtime import cp


class LiveDetectorSession:
    """Borrow a live scan without representing unacquired positions as counts.

    Completed compression blocks stay ANS encoded. Queries borrow the received
    prefix of the current block while acquisition appends beyond that prefix.
    Scientific operations use CUDA; only the resulting 2D arrays reach the host.
    """

    def __init__(self, acquisition):
        self.acquisition = acquisition
        self.scan_shape = acquisition.scan_shape
        self.detector_shape = acquisition.detector_shape
        self.shape = acquisition.shape
        self.device = f"cuda:{acquisition.device}"
        self.metadata = acquisition.metadata
        self.lock = threading.RLock()
        self.frame_lock = threading.RLock()
        self.received = -1
        self.encoded = 0
        self.session = self.source = None
        self.tail = None
        self.last_mask = self.last_image = None
        self._last_valid_mask = None
        self.last_received = -1
        self._tail_mask_indices = OrderedDict()
        self._tail_compute = None
        with cp.cuda.Device(acquisition.device):
            self.stream = cp.cuda.Stream(non_blocking=True)
            self.frame_stream = cp.cuda.Stream(non_blocking=True)
        with acquisition.lock:
            if acquisition._retired or acquisition.source.is_released:
                raise ValueError("This live acquisition was retired or released; select another acquisition.")
            acquisition._query_sessions += 1
        self._closed = False

    def _snapshot(self):
        if self._closed:
            raise ValueError("This live detector session is closed; open another session.")
        live = self.acquisition
        with live.lock:
            if live.source.is_released:
                raise ValueError("This live acquisition was released; start another acquisition.")
            if self.received == live.received:
                return
            if live.updated is not None:
                self.stream.wait_event(live.updated)
            ready = live.source.ready_scans
            if ready != self.encoded:
                if self.session is not None:
                    self.session.close()
                    self.session = None
                source = copy.copy(live.source)
                source.shape = (1, ready, *self.detector_shape)
                source.chunks = list(live.source.chunks)
                # None once scans were released from the device (a stream saved in parts as it arrives)
                total = live.source._detector_total
                source._detector_total = None if total is None else total.copy()
                self.source = source
                self.encoded = ready
            # Received patterns are immutable. The receiver retires the staging
            # allocation when it encodes a block; this view keeps it alive.
            self.tail = None if not live.staged else live.staging[:live.staged]
            self.received = live.received

    def _encoded_session(self):
        if self.session is None:
            self.session = prepare(self.source)
        return self.session

    def _sum_encoded_suffix(self, mask, first):
        """Sum the encoded chunks covering the unseen positions with the native indexes. Returns the first position
        summed and the sums from there: later than ``first`` when the positions before it were released from the
        device unseen (they stay not-a-number in the image)."""
        chunks = [chunk for chunk in self.source.chunks if chunk.first + chunk.scans > first]
        if not chunks:
            return self.encoded, np.empty(0, np.float32)
        origin = chunks[0].first
        if not origin:
            return first, self._encoded_session().masked_sum(mask).reshape(-1)[first:]
        first = max(first, origin)
        # Descriptors use coordinates relative to the query. Borrow the payloads
        # and index tables and change only the chunk offsets in this view.
        suffix = copy.copy(self.source)
        suffix.ready_scans = self.encoded - origin
        suffix.shape = (1, suffix.ready_scans, *self.detector_shape)
        suffix.chunks = [replace(chunk, first=chunk.first - origin) for chunk in chunks]
        suffix._detector_total = None
        query = prepare(suffix)
        try:
            return first, query.masked_sum(mask).reshape(-1)[first - origin:]
        finally:
            query.close()

    def masked_sum(self, mask):
        """Exact integer detector sums, rounded to float32 for display."""
        with self.lock, cp.cuda.Device(self.acquisition.device), self.stream:
            self._snapshot()
            unchanged = self.last_mask is not None and np.array_equal(mask, self.last_mask)
            if self.last_received == self.received and unchanged:
                return self.last_image
            result = self.last_image.copy() if unchanged else np.full(self.scan_shape, np.nan, np.float32)
            flat = result.reshape(-1)
            first = self.last_received if unchanged else 0
            # Newly encoded counts already have exact spatial indexes. Query
            # that prefix once instead of decoding many dense batches and
            # synchronizing each result; tail-only updates still reuse it.
            if self.encoded and (not unchanged or first < self.encoded):
                start, sums = self._sum_encoded_suffix(mask, first)
                flat[start:self.encoded] = sums
                first = self.encoded
            valid_mask = self._last_valid_mask if unchanged else None
            if self.tail is not None:
                start = max(first, self.encoded)
                if start < self.received:
                    if valid_mask is None:
                        valid_mask = np.asarray(mask, dtype=bool) & self.acquisition.source.valid_pixels
                    counts = self.tail[start - self.encoded:]
                    flat[start:self.received] = self._tail_masked_sum(counts, valid_mask)
            # Reuse only an unchanged acquisition and detector. Never mutate a
            # result already handed to the widget's asynchronous transport.
            if not unchanged:
                self.last_mask = np.array(mask, copy=True)
                self._last_valid_mask = valid_mask
            self.last_image, self.last_received = result, self.received
            return result

    def _tail_masked_sum(self, counts, valid_mask):
        """Sum tail patterns while reusing CudaKernelCompute and its GPU mask-index cache."""
        compute = self._tail_compute
        if compute is None:
            compute = CudaKernelCompute(counts)
            compute._mask_indices = self._tail_mask_indices
            self._tail_compute = compute
        else:
            n_frames = int(counts.shape[0])
            compute._data = counts
            compute._frames = counts
            compute.scan_shape = (1, n_frames)
            compute.n_frames = n_frames
            compute._torch = None
        try:
            return compute.masked_sum(valid_mask).reshape(-1)
        finally:
            # Never pin a retired staging buffer between polls.
            compute._data = compute._frames = None

    def frame(self, index: int):
        """Return a measured DP, or NaN where that position has not arrived or is no longer on the device."""
        if not 0 <= index < self.acquisition.total:
            raise IndexError(f"Scan index {index} is outside {self.scan_shape}.")
        live = self.acquisition
        # Point queries must not wait behind a virtual-image reduction or
        # rebuild its scan-sized query buffers when a compression block arrives.
        with self.frame_lock, cp.cuda.Device(live.device), self.frame_stream:
            if self._closed:
                raise ValueError("This live detector session is closed; open another session.")
            with live.lock:
                if live.source.is_released:
                    raise ValueError("This live acquisition was released; start another acquisition.")
                if index >= live.received or index < live.source.released_scans:
                    # not arrived yet, or released from the device once its part of the stream was on disk
                    return np.full(self.detector_shape, np.nan, np.float32)
                if live.updated is not None:
                    self.frame_stream.wait_event(live.updated)
                ready = live.source.ready_scans
                if index < ready:
                    source = copy.copy(live.source)
                    source.chunks = list(live.source.chunks)
                else:
                    frame = live.staging[index - ready]
                    valid = live.source.valid
            if index < ready:
                return source.decode_scan_range_device(index, index + 1)[0].get()
            return (frame * valid).get()

    def mean_pattern(self):
        """Mean of arrived positions only, with exact integer accumulation."""
        with self.lock, cp.cuda.Device(self.acquisition.device), self.stream:
            self._snapshot()
            if not self.received:
                return np.full(self.detector_shape, np.nan, np.float32)
            tail_len = 0 if self.tail is None else int(self.tail.shape[0])
            has_total = (
                self.encoded == 0
                or (
                    self.source is not None
                    and self.source._detector_total is not None
                    and self.source.released_scans == 0
                )
            )
            if has_total and self.encoded + tail_len == self.received:
                if self.encoded == 0:
                    values = self.tail.sum(axis=0, dtype=cp.uint64)
                elif tail_len == 0:
                    values = self.source._detector_total
                else:
                    values = self.source._detector_total + self.tail.sum(axis=0, dtype=cp.uint64)
                values = values * self.acquisition.source.valid
                return (values.astype(cp.float64) / self.received).astype(cp.float32).get()
        return self.reduce_frames(range(self.received))

    def reduce_frames(self, indices, mode: str = "mean"):
        """Reduce only acquired positions in the selection; omit missing ones."""
        if mode not in {"mean", "sum", "max"}:
            raise ValueError("Use mode='mean', 'sum' or 'max'.")
        with self.lock, cp.cuda.Device(self.acquisition.device), self.stream:
            self._snapshot()
            selected = np.asarray(list(indices), np.int64)
            if selected.size and (selected.min() < 0 or selected.max() >= self.acquisition.total):
                raise IndexError("A selected position is outside the scan.")
            selected = selected[selected < self.received]
            if not selected.size:
                return np.full(self.detector_shape, np.nan, np.float32)
            encoded = selected[selected < self.encoded]
            tail = selected[selected >= self.encoded] - self.encoded
            values = cp.zeros(self.detector_shape, cp.uint64)
            if encoded.size:
                values = cp.asarray(self._encoded_session().reduce_frames(encoded, mode="max" if mode == "max" else "sum"), dtype=cp.uint64)
            if tail.size:
                pending = self.tail[cp.asarray(tail)]
                reduced = pending.max(axis=0) if mode == "max" else pending.sum(axis=0, dtype=cp.uint64)
                values = cp.maximum(values, reduced) if mode == "max" else values + reduced
            values *= self.acquisition.source.valid
            if mode == "mean":
                return (values.astype(cp.float64) / selected.size).astype(cp.float32).get()
            return values.get()

    def close(self):
        """Release query buffers and, for the final viewer, any discarded counts."""
        with self.lock, self.frame_lock, cp.cuda.Device(self.acquisition.device), self.stream:
            if self._closed:
                return
            self.stream.synchronize()
            self.frame_stream.synchronize()
            if self.session is not None:
                self.session.close()
            self.session = self.source = self.tail = None
            self.last_mask = self.last_image = self._last_valid_mask = None
            self._tail_compute = None
            self._tail_mask_indices.clear()
            self.last_received = -1
            self.received, self.encoded = -1, 0
            self._closed = True
            with self.acquisition.lock:
                self.acquisition._query_sessions -= 1
                if self.acquisition._retired and not self.acquisition._query_sessions:
                    self.acquisition.release()
