"""Encode one scan from detector batches as they arrive: the GPU backend of live acquisition.

A receiver (the Holoscan RDMA pipeline, outside this package) hands over consecutive batches of
uncompressed diffraction patterns that are already on the GPU, each labelled by the image id of its
first pattern. ``LiveEncoder`` treats each batch exactly as ``io.load`` treats a block read from an HDF5 file:
the detector's flagged pixels are corrected by the same CUDA corrector and the
counts are appended to the same lossless resident store. ``finish`` returns the
``Dataset4dstem`` that ``io.load`` would have returned for the same counts, so
every downstream algorithm (DirectPtycho, detector products) sees no difference
between a live acquisition and a recorded one.

No streaming is handled here: receiving, queues, threads and the acquisition lifecycle belong to the
caller; this module owns scan placement, ANS encoding and residency only.
"""

from collections import deque
import math
import threading
import time
import uuid

import numpy as np

from quantem.gpu.device.cuda_runtime import cp
from quantem.gpu.formats.qem.snapshot import INTEGER_CODEC
from quantem.gpu.io import arrays
from quantem.gpu.io.dataset import Dataset4dstem, resident_metadata
from quantem.gpu.resident.cuda.counts import StreamedCounts
from quantem.gpu.resident.cuda.hot_pixels import CUDAHotPixelCorrector
from quantem.gpu.resident.hot_pixels import normalize_hot_pixel_correction


class IncompleteAcquisition(RuntimeError):
    """The series ended before every scan position arrived."""


class LiveEncoder:
    """Assemble one scan from consecutive decoded batches into an ``io.load``-equivalent dataset.

    ``scan_shape`` and ``detector_shape`` come from the acquisition (the detector's START
    message gives the detector shape; the scan shape is configured, because the
    detector announces only an image count). ``pixel_mask`` is the detector's START
    pixel mask (nonzero = flagged), handled by ``hot_pixel_correction`` exactly as
    ``io.load`` handles the mask stored in a master file. Batches must arrive in scan
    order: image id ``k`` is scan position ``(k // cols, k % cols)``.
    """

    CHUNK_PATTERNS = 4096  # patterns encoded together; see __init__

    def __init__(self, scan_shape, detector_shape, *, pixel_mask=None, device="cuda:0",
                 hot_pixel_correction: str = "median", dtype="uint16", metadata=None):
        self.scan_shape = tuple(int(side) for side in scan_shape)
        self.detector_shape = tuple(int(side) for side in detector_shape)
        self.shape = (*self.scan_shape, *self.detector_shape)
        self.dtype = np.dtype(dtype)
        self.device = int(str(device).split(":")[-1])
        self.pixel_mask = None if pixel_mask is None else np.asarray(pixel_mask)
        self.metadata = dict(metadata or {})
        self.identifier = uuid.uuid4().hex
        self.lock = threading.RLock()
        self._add_lock = threading.Lock()
        self._inflight = deque()
        self._query_sessions = 0
        self._retired = False
        self.updated = None
        self.received = 0
        # Small batches wait here and are encoded together: each encode call costs ~15 ms whatever its size, and
        # ANS codes each pixel over 512-scan runs, so chunks of 4096 keep both the rate and the compression of
        # encoding the whole frame (64-pattern batches alone: 4,500 patterns/s and 58% larger).
        self.staging, self.staged = None, 0
        self.started = time.perf_counter()
        method = normalize_hot_pixel_correction(hot_pixel_correction)
        self._method = method
        with cp.cuda.Device(self.device):
            self.corrector = CUDAHotPixelCorrector(self.pixel_mask, method)
            valid = np.ones(self.detector_shape, bool)
            # As in io.load: pixels the corrector does not repair are excluded from scientific sums.
            if self.pixel_mask is not None and not self.corrector.record["applied"]:
                valid &= self.pixel_mask == 0
            self.source = StreamedCounts(self.shape, self.dtype, valid)

    @property
    def total(self) -> int:
        return math.prod(self.scan_shape)

    @property
    def complete(self) -> bool:
        return self.received == self.total

    def memory_snapshot(self) -> dict:
        """Describe published encoding progress and owned buffers without device work.

        Progress reflects completed batches. The staging tail has arrived but
        has not yet been ANS encoded. A source filename is supplied only when
        recorded in the acquisition metadata.

        Returns
        -------
        dict
            Identity, source provenance, encoding, completed DP counts and
            owned buffer sizes in bytes. Index bytes are part of resident bytes.

        Examples
        --------
        >>> acquisition.memory_snapshot()["encoded"]
        """
        with self.lock:
            return {
                "id": self.identifier,
                "name": str(self.metadata.get("name") or self.metadata.get("series") or "Acquisition"),
                "source_path": str(self.metadata.get("source_path") or ""),
                "device": f"cuda:{self.device}",
                "shape": list(self.shape),
                "dtype": self.dtype.name,
                "encoding": "ANS",
                "received": self.received,
                "encoded": 0 if self.source.is_released else self.source.ready_scans,
                "total": self.total,
                "resident_bytes": int(self.source.nbytes),
                "index_bytes": int(self.source.index_nbytes),
                "staging_bytes": 0 if self.staging is None else int(self.staging.nbytes),
            }

    def add(self, first_image_id: int, patterns) -> None:
        """Correct and retain one batch of decoded patterns ``(n, det_row, det_col)``.

        Flagged pixels are corrected in place in ``patterns`` before encoding, as ``io.load``
        does with its decode buffer; pass a batch this encoder may modify (copy a borrowed receiver
        buffer first). ``first_image_id`` must be the next expected image: the resident store encodes
        consecutive scan chunks, and a gap or repeat is a transport fault the receiver
        must resolve (reorder or reject) before handing the batch over.
        """
        with self._add_lock, cp.cuda.Device(self.device):
            self._add(first_image_id, patterns)

    def _mask_flagged_pixels(self, first) -> None:
        """No pixel mask announced: the pixels at the counter's maximum (2**16 - 1 or 2**32 - 1, never a count) in
        every pattern of the first batch are the detector's flagged pixels; they are filled by the same correction
        as an announced mask. 8-bit counts are left alone: 255 can be a real count. (2026-11-16: the ARINA stream
        announced no mask and six flagged pixels at 65535 reached every scan.)"""
        if self._method == "none" or self.dtype not in (np.dtype("uint16"), np.dtype("uint32")):
            return
        flagged = cp.all(first == np.iinfo(self.dtype).max, axis=0)
        if not bool(flagged.any()):
            return
        pixel_mask = flagged.get().astype(np.uint32)
        corrector = CUDAHotPixelCorrector(pixel_mask, self._method)
        source_note = (f"{int(flagged.sum())} pixels at {np.iinfo(self.dtype).max} in every "
                       "pattern of the first batch (no mask announced)")
        with self.lock:
            self.pixel_mask = pixel_mask
            self.corrector = corrector
            self.metadata["pixel_mask_source"] = source_note

    def _encode_chunk(self, batch, *, blocks, ready_scans, appended_bytes, keeps_total):
        """Encode one contiguous batch into a retained Chunk without holding ``self.lock``."""
        scratch = object.__new__(StreamedCounts)
        scratch.shape = self.shape
        scratch.dtype = self.dtype
        scratch.device = self.device
        scratch.valid_pixels = self.source.valid_pixels
        scratch.valid = self.source.valid
        scratch.encoding = self.source.encoding
        scratch.decoding = self.source.decoding
        scratch.kernels = self.source.kernels
        scratch.chunks = []
        scratch.is_released = False
        scratch.ready_scans = ready_scans
        scratch.released_scans = 0
        scratch.spatial_index = self.source.spatial_index
        scratch._detector_total = (
            cp.zeros(self.detector_shape, cp.uint64)
            if (keeps_total and ready_scans > 0)
            else None
        )
        scratch._parked = None
        scratch._blocks = blocks
        scratch._appended_bytes = appended_bytes
        scratch.load_metrics = {"encode_seconds": 0.0, "index_seconds": 0.0}
        scratch.append(batch)
        return (
            scratch.chunks[0],
            scratch._detector_total,
            scratch.load_metrics["encode_seconds"],
            scratch.load_metrics["index_seconds"],
            scratch._blocks,
            scratch._appended_bytes,
        )

    def _drain_inflight(self, *, sync: bool = False) -> None:
        """Release in-flight batch buffers whose queued GPU copies have completed."""
        if sync:
            if self._inflight:
                self._inflight[-1][0].synchronize()
                self._inflight.clear()
            return
        while self._inflight and self._inflight[0][0].done:
            self._inflight.popleft()
        if len(self._inflight) >= 4:
            self._inflight[0][0].synchronize()
            self._inflight.popleft()

    def _add(self, first_image_id: int, patterns) -> None:
        with self.lock:
            if self.source.is_released:
                raise ValueError("This live acquisition was released; start another acquisition.")
            if first_image_id != self.received:
                raise ValueError(
                    f"Expected image {self.received}, got a batch starting at {first_image_id}: "
                    "batches must arrive in scan order without gaps or repeats."
                )
            received = self.received
            staging = self.staging
            staged = self.staged
            ready_scans = self.source.ready_scans
            blocks = self.source._blocks
            appended_bytes = self.source._appended_bytes
            keeps_total = self.source.spatial_index and (
                self.source._detector_total is not None or not ready_scans
            )
            needs_mask = received == 0 and self.pixel_mask is None
            corrector = self.corrector

        raw = cp.asarray(patterns)
        if raw.dtype != self.dtype or raw.ndim != 3 or raw.shape[1:] != self.detector_shape:
            raise ValueError(
                f"Batch must be {self.dtype} (n, {self.detector_shape[0]}, {self.detector_shape[1]}); "
                f"got {raw.dtype} {raw.shape}."
            )
        if raw.device.id != self.device:
            raise ValueError(f"Batch is on cuda:{raw.device.id}; this acquisition lives on cuda:{self.device}.")
        count = raw.shape[0]
        if received + count > self.total:
            raise ValueError(f"Batch overruns the {self.total}-pattern scan.")

        self._drain_inflight()
        raw = cp.ascontiguousarray(raw)
        if needs_mask:
            self._mask_flagged_pixels(raw)
            corrector = self.corrector
        corrector.apply(raw)

        # Stage and encode outside self.lock so concurrent viewers (frame/masked_sum/snapshot)
        # never block behind ~30 ms ANS chunk encodes. Writes only touch staging[staged:],
        # leaving the published prefix staging[:self.staged] immutable.
        encoded_chunks = []
        offset = 0
        while offset < count:
            if staged == 0 and count - offset >= self.CHUNK_PATTERNS:
                # whole chunks of a large batch are encoded where they are, without a copy
                whole = (count - offset) // self.CHUNK_PATTERNS * self.CHUNK_PATTERNS
                chunk, chunk_total, enc_s, idx_s, blocks, appended_bytes = self._encode_chunk(
                    raw[offset:offset + whole],
                    blocks=blocks,
                    ready_scans=ready_scans,
                    appended_bytes=appended_bytes,
                    keeps_total=keeps_total,
                )
                encoded_chunks.append((chunk, chunk_total, enc_s, idx_s))
                ready_scans += whole
                offset += whole
                continue
            if staging is None:
                staging = cp.empty((self.CHUNK_PATTERNS, *self.detector_shape), self.dtype)
            take = min(count - offset, self.CHUNK_PATTERNS - staged)
            staging[staged:staged + take] = raw[offset:offset + take]
            staged += take
            offset += take
            if staged == self.CHUNK_PATTERNS:
                chunk, chunk_total, enc_s, idx_s, blocks, appended_bytes = self._encode_chunk(
                    staging[:staged],
                    blocks=blocks,
                    ready_scans=ready_scans,
                    appended_bytes=appended_bytes,
                    keeps_total=keeps_total,
                )
                encoded_chunks.append((chunk, chunk_total, enc_s, idx_s))
                ready_scans += staged
                staging, staged = None, 0
        if received + count == self.total and staged:
            chunk, chunk_total, enc_s, idx_s, blocks, appended_bytes = self._encode_chunk(
                staging[:staged],
                blocks=blocks,
                ready_scans=ready_scans,
                appended_bytes=appended_bytes,
                keeps_total=keeps_total,
            )
            encoded_chunks.append((chunk, chunk_total, enc_s, idx_s))
            ready_scans += staged
            staging, staged = None, 0

        # Track completion of queued staging copies via a CUDA Event instead of a blocking
        # stream.synchronize(): keeping raw referenced until the event finishes prevents CuPy's
        # pool from handing its block to another thread's stream mid-copy.
        copy_event = None
        if staged:
            copy_event = cp.cuda.Event()
            copy_event.record()
            self._inflight.append((copy_event, raw))

        with self.lock:
            if self.source.is_released:
                raise ValueError("This live acquisition was released; start another acquisition.")
            for chunk, chunk_total, enc_s, idx_s in encoded_chunks:
                self.source.chunks.append(chunk)
                self.source.ready_scans += chunk.scans
                if chunk_total is not None:
                    if self.source._detector_total is not None:
                        self.source._detector_total = self.source._detector_total + chunk_total
                    elif self.source.released_scans == 0 and self.source.ready_scans == chunk.scans:
                        self.source._detector_total = chunk_total
                self.source.load_metrics["encode_seconds"] += enc_s
                self.source.load_metrics["index_seconds"] += idx_s
            if encoded_chunks:
                self.source._blocks = blocks
                self.source._appended_bytes = appended_bytes
            self.staging, self.staged = staging, staged
            self.received += count
            if encoded_chunks or copy_event is None:
                updated = cp.cuda.Event()
                updated.record()
                self.updated = updated
            else:
                self.updated = copy_event

    def finish(self) -> Dataset4dstem:
        """Return the completed acquisition as the dataset ``io.load`` returns for the same counts."""
        if not self.complete:
            raise IncompleteAcquisition(
                f"{self.received} of {self.total} patterns arrived; an incomplete scan is not returned as data."
            )
        metadata = dict(self.metadata)
        metadata.update(
            resident_metadata(self.shape, self.dtype, self.source.nbytes, backend="cuda"),
            source_dtype=self.dtype.name,
            acquisition_id=self.identifier,
            source_read_passes=1,
            source_logical_tensor_bytes=math.prod(self.shape) * self.dtype.itemsize,
            index_bytes=self.source.index_nbytes,
            pixel_mask=self.pixel_mask,
            resident_profile=INTEGER_CODEC,
            **arrays.correction_metadata(self.corrector.record),
            load_timings={"resident_ready_seconds": time.perf_counter() - self.started},
        )
        with self._add_lock, self.lock:
            with cp.cuda.Device(self.device):
                self._drain_inflight(sync=True)
        return Dataset4dstem(self.source, metadata)

    def detector_session(self):
        """Query arrived positions while the acquisition is still receiving.

        Unacquired positions return NaN, distinct from a measured zero. Queries
        borrow immutable ANS chunks and the bounded, unencoded tail. Close the
        session when its viewer retires so discarded counts can be released.
        """
        from quantem.gpu.streaming.preview import LiveDetectorSession

        return LiveDetectorSession(self)

    def release(self) -> None:
        """Free the resident counts of an acquisition that will not be finished."""
        with self._add_lock, self.lock:
            with cp.cuda.Device(self.device):
                self._drain_inflight(sync=True)
            self.staging, self.staged = None, 0
            self.source.release()

    def _retire(self) -> None:
        """Release a discarded acquisition after its existing viewers close."""
        with self.lock:
            self._retired = True
            if not self._query_sessions:
                self.release()
