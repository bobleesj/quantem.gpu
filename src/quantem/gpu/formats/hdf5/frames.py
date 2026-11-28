"""Locate the detector frames of an HDF5 master without reading them.

A bitshuffle+LZ4 master stores one detector frame per HDF5 chunk, spread over
external data files. Bounded GPU loads need the byte offset and size of every
frame chunk and the start of every LZ4 block inside it, so they can read only
the selected frames and decode their blocks in parallel. Everything here reads
file headers and compressed bytes on the host; nothing touches a GPU.
"""

import ctypes
import hashlib
import json
import math
import os
import re
import tempfile
from dataclasses import dataclass
from functools import lru_cache

import h5py
import numpy as np
from h5py._objects import phil
from numba import carray, cfunc, njit, prange, types

# Bitshuffle block size; must match the hdf5plugin format so other readers decode the files.
BLOCK_SIZE: int = 8192

# Parsed chunk indexes per (master, chunk names), with the file signatures
# that prove they still describe the files on disk.
_MASTER_FRAME_SOURCE_CACHE: dict[
    tuple[str, tuple[str, ...]], tuple[list[dict], list[dict]]
] = {}
_FRAME_SOURCE_CACHE_ENV = "QUANTEM_GPU_HDF5_FRAME_SOURCE_CACHE_DIR"


@dataclass(frozen=True)
class DetectorSource:
    """One detector dataset of a master: its member name, file, dataset path and link kind."""

    name: str
    path: str
    dataset_path: str
    external: bool


def detector_sources(master: h5py.File) -> list[DetectorSource]:
    """List the detector datasets of an open master: ``data_NNNNNN`` members, or one ``data``.

    Arina writes each block of frames to its own file and links it from the
    master as ``entry/data/data_000001``, ``data_000002``, ...; a
    self-contained master stores ``entry/data/data``. Link targets resolve
    against the master's folder, never a guessed file name, so a renamed master
    still reads the files it links. Returns an empty list without ``entry/data``.
    """
    data_group = master.get("entry/data")
    if data_group is None:
        return []
    names = sorted(name for name in data_group if re.fullmatch(r"data_\d{6}", name))
    if not names and "data" in data_group:
        names = ["data"]
    master_path = os.path.abspath(master.filename)
    sources = []
    for name in names:
        link = data_group.get(name, getlink=True)
        if isinstance(link, h5py.ExternalLink):
            filename = os.fsdecode(os.fspath(link.filename))
            if not os.path.isabs(filename):
                filename = os.path.join(os.path.dirname(master_path), filename)
            path = os.path.abspath(os.path.expanduser(filename))
            sources.append(DetectorSource(name, path, str(link.path), True))
        else:
            sources.append(DetectorSource(name, master_path, f"{data_group.name}/{name}", False))
    return sources


def frame_stack_shape(dataset: h5py.Dataset) -> tuple[int, int, int] | None:
    """Return ``(frames, rows, columns)`` of a detector frame stack, else None.

    Arina stores ``(frames, rows, columns)``. DECTRIS-DAQ (NXmx) adds a
    threshold-channel axis, ``(frames, 1, rows, columns)``; one channel carries
    no information and its frames are the same ``(rows, columns)`` images.

    Parameters
    ----------
    dataset : h5py.Dataset
        Candidate detector dataset.

    Returns
    -------
    tuple of int or None
        Frame count and detector shape, or None for any other layout.
    """
    shape = tuple(int(size) for size in dataset.shape)
    if len(shape) == 3:
        return shape
    if len(shape) == 4 and shape[1] == 1:
        return (shape[0], shape[2], shape[3])
    return None


@dataclass(frozen=True)
class FrameDataset:
    """Frames ``first:stop`` of one stored (non-virtual) detector dataset."""

    path: str
    dataset_path: str
    first: int
    stop: int


def frame_datasets(dataset: h5py.Dataset) -> list[FrameDataset]:
    """Resolve a detector dataset to the stored datasets that hold its frames, in frame order.

    A stored dataset resolves to itself. A virtual dataset (DECTRIS-DAQ writes
    ``entry/data/data`` as a map onto its ``*_data_NNNNNN.h5`` files) has no
    chunks of its own, so each mapped block becomes a frame range of its
    source dataset.

    Parameters
    ----------
    dataset : h5py.Dataset
        Stored or virtual detector dataset.

    Returns
    -------
    list of FrameDataset
        Stored frame ranges whose concatenation is the dataset's frames.

    Raises
    ------
    ValueError
        If a virtual map does not copy whole frames along the first axis, or
        leaves frames unmapped.
    """
    filename = os.path.abspath(dataset.file.filename)
    if not dataset.is_virtual:
        return [FrameDataset(filename, dataset.name, 0, int(dataset.shape[0]))]
    stack = frame_stack_shape(dataset)
    if stack is None:
        raise ValueError(f"Virtual detector dataset {dataset.name!r} has shape {dataset.shape}, not a frame stack.")
    frame_points = math.prod(dataset.shape[1:])
    frame_last = [size - 1 for size in dataset.shape[1:]]
    parts = []
    for mapping in dataset.virtual_sources():
        (v_first, *v_rest_first), (v_last, *v_rest_last) = mapping.vspace.get_select_bounds()
        frames = v_last - v_first + 1
        source = mapping.file_name
        if source == ".":
            path = filename
        else:
            path = source if os.path.isabs(source) else os.path.join(os.path.dirname(filename), source)
        path = os.path.abspath(path)
        whole_frames = (
            list(v_rest_first) == [0] * (dataset.ndim - 1)
            and list(v_rest_last) == frame_last
            and mapping.vspace.get_select_npoints() == frames * frame_points
        )
        if mapping.src_space.get_select_type() == h5py.h5s.SEL_ALL:
            # DECTRIS-DAQ maps each whole source dataset and records no source extent.
            with h5py.File(path, "r") as handle:
                source_shape = handle[mapping.dset_name].shape
            s_first = 0
            whole_frames = whole_frames and tuple(source_shape) == (frames, *dataset.shape[1:])
        else:
            (s_first, *s_rest_first), (s_last, *s_rest_last) = mapping.src_space.get_select_bounds()
            whole_frames = (
                whole_frames
                and list(s_rest_first) == [0] * (dataset.ndim - 1)
                and list(s_rest_last) == frame_last
                and s_last - s_first + 1 == frames
                and mapping.src_space.get_select_npoints() == frames * frame_points
            )
        if not whole_frames:
            raise ValueError(f"Virtual detector dataset {dataset.name!r} maps partial frames; read it through HDF5.")
        parts.append((v_first, FrameDataset(path, mapping.dset_name, s_first, s_first + frames)))
    parts.sort(key=lambda item: item[0])
    cursor = 0
    for v_first, part in parts:
        if v_first != cursor:
            raise ValueError(f"Virtual detector dataset {dataset.name!r} leaves frames {cursor}-{v_first - 1} unmapped.")
        cursor += part.stop - part.first
    if cursor != stack[0]:
        raise ValueError(f"Virtual detector dataset {dataset.name!r} maps {cursor} of {stack[0]} frames.")
    return [part for _, part in parts]


def is_bitshuffle_frame_dataset(dataset: h5py.Dataset) -> bool:
    """Return whether every frame of ``dataset`` is its own bitshuffle+LZ4 HDF5 chunk.

    This is the layout the GPU decoders read directly. A virtual dataset
    qualifies when all of its source datasets do.

    Parameters
    ----------
    dataset : h5py.Dataset
        Stored or virtual detector dataset.

    Returns
    -------
    bool
        True when the GPU chunk reader can load the dataset.
    """
    if dataset.is_virtual:
        try:
            parts = frame_datasets(dataset)
            for part in parts:
                with h5py.File(part.path, "r") as handle:
                    if not is_bitshuffle_frame_dataset(handle[part.dataset_path]):
                        return False
        except (OSError, KeyError, ValueError):
            return False
        return bool(parts)
    if frame_stack_shape(dataset) is None or dataset.chunks is None:
        return False
    if any(int(size) != 1 for size in dataset.chunks[: dataset.ndim - 2]):
        return False
    plist = dataset.id.get_create_plist()
    # 32008 is the registered HDF5 filter id of bitshuffle+LZ4.
    return 32008 in {plist.get_filter(index)[0] for index in range(plist.get_nfilters())}


def _master_frame_datasets(sources: list[DetectorSource]) -> tuple[list[FrameDataset], bool]:
    """Stored frame datasets of all detector sources of a master, in frame order.

    Returns the frame datasets and whether any source was a virtual dataset.
    """
    parts = []
    virtual = False
    for source in sources:
        with h5py.File(source.path, "r") as handle:
            dataset = handle[source.dataset_path]
            virtual = virtual or dataset.is_virtual
            parts.extend(frame_datasets(dataset))
    return parts, virtual


def master_frame_sources(filepath: str) -> list[dict]:
    """Return the detector-frame chunk index for one master.

    Sparse reads need the byte offset of every frame chunk. Indexing is
    reused from process memory, then from the disk cache, and rebuilt only
    when a file signature changed.
    """
    with h5py.File(filepath, "r") as master:
        sources = detector_sources(master)
    chunk_names = [source.name for source in sources]
    abs_path = os.path.abspath(filepath)
    key = (abs_path, tuple(chunk_names))
    cached = _MASTER_FRAME_SOURCE_CACHE.get(key)
    if cached is not None:
        signatures, infos = cached
        if all(_file_stat_signature(item["path"]) == item for item in signatures):
            return infos
        del _MASTER_FRAME_SOURCE_CACHE[key]

    disk_cache_path = _frame_source_cache_path(filepath, chunk_names)
    # Virtual datasets resolve to the stored datasets that hold their chunks.
    parts, virtual = _master_frame_datasets(sources)
    # The file signature that keys the chunk-index caches.
    signature = {
        "master": _file_stat_signature(filepath),
        "sources": [
            {
                **_file_stat_signature(source.path),
                "dataset_path": source.dataset_path,
            }
            for source in sources
        ],
        "chunk_names": chunk_names,
    }
    if virtual:
        # Only virtual masters record their resolved files, so existing Arina caches stay valid.
        signature["frame_datasets"] = [
            {**_file_stat_signature(part.path), "dataset_path": part.dataset_path,
             "first": part.first, "stop": part.stop}
            for part in parts
        ]
    file_signatures = [signature["master"], *[
        {name: value for name, value in item.items() if name not in {"dataset_path", "first", "stop"}}
        for item in [*signature["sources"], *signature.get("frame_datasets", [])]
    ]]
    if disk_cache_path is not None:
        cached = _load_frame_source_disk_cache(
            disk_cache_path,
            signature=signature,
        )
        if cached is not None:
            _MASTER_FRAME_SOURCE_CACHE[key] = (file_signatures, cached)
            return cached

    source_infos: list[dict] = []
    for part in parts:
        with h5py.File(part.path, "r") as detector_file:
            dataset = detector_file[part.dataset_path]
            stack = frame_stack_shape(dataset)
            if stack is None:
                raise ValueError(
                    "The GPU chunk reader reads (frames, rows, columns) or single-channel "
                    f"(frames, 1, rows, columns) detector data; got {dataset.shape} in {part.path}"
                )
            if dataset.chunks is None or any(int(size) != 1 for size in dataset.chunks[: dataset.ndim - 2]):
                raise ValueError(
                    "The GPU chunk reader needs one detector frame per "
                    f"HDF5 chunk; got chunks={dataset.chunks} in {part.path}"
                )
            chunk_infos = np.asarray(chunk_locations(dataset), dtype=np.uint64)
            if part.first or part.stop != stack[0]:
                if len(chunk_infos) < part.stop:
                    raise ValueError(
                        f"{part.path} holds {len(chunk_infos)} written frame chunks; "
                        f"its virtual map reads frames {part.first}-{part.stop - 1}."
                    )
                chunk_infos = chunk_infos[part.first:part.stop]
            source_infos.append(
                {
                    "path": part.path,
                    "dataset_path": part.dataset_path,
                    "n_frames": part.stop - part.first,
                    "frame_shape": stack[1:],
                    "dtype": dataset.dtype,
                    "chunk_infos": chunk_infos,
                }
            )
    _MASTER_FRAME_SOURCE_CACHE[key] = (file_signatures, source_infos)
    if disk_cache_path is not None:
        _write_frame_source_disk_cache(
            disk_cache_path,
            signature=signature,
            source_infos=source_infos,
        )
    return source_infos


def _file_stat_signature(path: str) -> dict[str, str | int]:
    """Return the small file signature needed to validate an IO metadata cache."""
    stat = os.stat(path)
    return {
        "path": os.path.abspath(path),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def _frame_source_cache_path(filepath: str, chunk_names: list[str]) -> str | None:
    """Return the private disk-cache path for source chunk metadata."""
    configured = os.environ.get(_FRAME_SOURCE_CACHE_ENV)
    if configured is None:
        cache_dir = os.path.join(
            os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache")),
            "quantem-gpu",
            "frame-sources",
        )
    elif not configured.strip():
        return None
    else:
        cache_dir = os.path.expanduser(configured)
    try:
        os.makedirs(cache_dir, exist_ok=True)
    except OSError:
        return None
    payload = repr(
        (os.path.abspath(filepath), tuple(str(name) for name in chunk_names))
    ).encode("utf-8")
    key = hashlib.sha256(payload).hexdigest()
    return os.path.join(cache_dir, f"{key}.npz")


def _load_frame_source_disk_cache(
    cache_path: str,
    *,
    signature: dict,
) -> list[dict] | None:
    """Load cached frame-source metadata when every file signature still matches.

    A missing, stale, or unreadable cache returns None so the caller rebuilds
    the chunk index from the HDF5 files.
    """
    try:
        with np.load(cache_path, allow_pickle=False) as cached:
            metadata = json.loads(cached["metadata"].tobytes())
            if metadata.get("signature") != signature:
                return None
            source_infos = []
            for index, info in enumerate(metadata.get("source_infos", [])):
                item = dict(info)
                item["dtype"] = np.dtype(item["dtype"])
                item["frame_shape"] = tuple(int(size) for size in item["frame_shape"])
                chunk_infos = np.asarray(cached[f"chunks_{index}"], dtype=np.uint64)
                if chunk_infos.ndim != 2 or chunk_infos.shape[1:] != (2,):
                    return None
                item["chunk_infos"] = chunk_infos
                source_infos.append(item)
    except (KeyError, OSError, TypeError, ValueError):
        return None
    return source_infos or None


def _write_frame_source_disk_cache(
    cache_path: str,
    *,
    signature: dict,
    source_infos: list[dict],
) -> None:
    """Write cached frame-source metadata atomically for future worker processes.

    Indexing every HDF5 chunk of a large master costs seconds; the cache lets
    fresh processes skip it. A failed write leaves no partial file behind.
    """
    serial_infos: list[dict] = []
    arrays: dict[str, np.ndarray] = {}
    for index, info in enumerate(source_infos):
        item = dict(info)
        item["dtype"] = np.dtype(item["dtype"]).str
        item["frame_shape"] = [int(size) for size in item["frame_shape"]]
        arrays[f"chunks_{index}"] = np.asarray(
            item.pop("chunk_infos"), dtype=np.uint64
        )
        serial_infos.append(item)
    metadata = {"signature": signature, "source_infos": serial_infos}
    arrays["metadata"] = np.frombuffer(
        json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode(),
        dtype=np.uint8,
    )
    cache_dir = os.path.dirname(cache_path)
    fd, tmp_path = tempfile.mkstemp(
        prefix=".frame_source_", suffix=".tmp", dir=cache_dir
    )
    try:
        with os.fdopen(fd, "wb") as handle:
            np.savez(handle, **arrays)
        os.replace(tmp_path, cache_path)
    except (OSError, TypeError, ValueError):
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def chunk_locations(dataset: h5py.Dataset) -> np.ndarray:
    """Return allocated chunk offsets and sizes in HDF5 iteration order."""
    # Use h5py's lock because its linked HDF5 library need not be thread-safe.
    # It also serializes lazy callback compilation across simultaneous loads.
    with phil:
        native = _native_iterator()
        if native is None:
            return _chunk_locations_python(dataset)
        # Size for acquired chunks, not the potentially huge declared extent
        # of an unfinished scan. Enumeration performs no evidence reads.
        capacity = dataset.id.get_num_chunks()
        output = np.empty(2 + 2 * capacity, dtype=np.uint64)
        output[:2] = capacity, 0
        _, iterate, callback = native
        status = iterate(dataset.id.id, 0, callback.address, output.ctypes.data)
        if status != 0:
            raise OSError(
                f"Cannot enumerate HDF5 chunks in {dataset.name!r}; "
                "check that the source is complete and readable."
            )
        count = int(output[1])
        return output[2:2 + 2 * count].reshape(-1, 2)


@lru_cache(maxsize=1)
def _native_iterator():
    """Resolve symbols from h5py's own library, never a second HDF5 install."""
    try:
        library = ctypes.CDLL(h5py.h5d.__file__)
        iterate = library.H5Dchunk_iter
    except (OSError, AttributeError):
        return None
    iterate.argtypes = [
        ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p, ctypes.c_void_p,
    ]
    iterate.restype = ctypes.c_int
    signature = types.intc(
        types.CPointer(types.uint64), types.uintc,
        types.uint64, types.uint64, types.voidptr,
    )
    return library, iterate, cfunc(signature, cache=True)(_collect_chunk)


def _collect_chunk(offset, filter_mask, address, size, context):
    """Append to a capacity-checked array owned by the synchronous caller.

    The five parameters are fixed by HDF5's ``H5D_chunk_iter_op_t`` callback;
    only the chunk's file address and stored size are recorded.
    """
    header = carray(context, (2,), dtype=np.uint64)
    capacity, count = header[0], header[1]
    if count >= capacity:
        return -1
    output = carray(context, (2 + 2 * capacity,), dtype=np.uint64)
    output[2 + 2 * count] = address
    output[3 + 2 * count] = size
    header[1] = count + 1
    return 0


def _chunk_locations_python(dataset: h5py.Dataset) -> np.ndarray:
    """Retain the h5py reference when direct library symbols are unavailable."""
    locations = []
    dataset.id.chunk_iter(
        lambda info: locations.append((info.byte_offset, info.size))
    )
    return np.asarray(locations, dtype=np.uint64).reshape(-1, 2)


def parse_headers(
    pinned_buffer, chunk_sizes, chunk_offsets, block_starts_out,
    block_counts_out, n_frames, n_blocks_per_frame, *, thread_pool=None,
):
    """Parse chunk headers with the cheapest scheduler for the batch size.

    Launching Numba's parallel worker team costs more than it saves on
    bounded streaming batches, so only very large batches use it.
    """
    frame_count = int(n_frames)
    if thread_pool is not None and 8192 <= frame_count <= 32768:
        blocks_per_frame = int(n_blocks_per_frame)
        frames_per_worker = (frame_count + 3) // 4

        def parse_slice(first):
            stop = min(first + frames_per_worker, frame_count)
            _parse_headers_serial(
                pinned_buffer, chunk_sizes[first:stop], chunk_offsets[first:stop],
                block_starts_out[first * blocks_per_frame:stop * blocks_per_frame],
                block_counts_out[first:stop], stop - first, blocks_per_frame,
            )

        # Reads have completed. Reuse their workers and disjoint output slices
        # instead of starting Numba's much larger parallel worker team.
        list(thread_pool.map(parse_slice, range(0, frame_count, frames_per_worker)))
        return
    parser = _parse_headers_serial if frame_count <= 32768 else _parse_headers
    parser(
        pinned_buffer, chunk_sizes, chunk_offsets, block_starts_out,
        block_counts_out, n_frames, n_blocks_per_frame,
    )


@njit(cache=True, inline="always")
def _parse_frame_header(
    pinned_buffer,
    chunk_sizes,
    chunk_offsets,
    block_starts_out,
    block_counts_out,
    i,
    n_blocks_per_frame,
):
    """Locate the compressed LZ4 blocks of one bitshuffle+LZ4 HDF5 chunk.

    The chunk starts with a 12-byte big-endian header (8-byte uncompressed
    size, 4-byte block size); each block carries a 4-byte big-endian length.
    The GPU decoder needs every block's start offset to decode in parallel.

    The walk stays inside the chunk and must end at its last byte. A chunk
    that is cut short or damaged (a file still being written, a bad copy)
    records zero blocks, which ``FrameReader.prepare`` refuses; an unchecked
    walk would read past the chunk and write block starts past the frame's.
    """
    offset = chunk_offsets[i]
    chunk = pinned_buffer[offset : offset + chunk_sizes[i]]
    block_counts_out[i] = 0
    if chunk.shape[0] < 12:
        return
    uncompressed_size = (
        int(chunk[0]) << 56
        | int(chunk[1]) << 48
        | int(chunk[2]) << 40
        | int(chunk[3]) << 32
        | int(chunk[4]) << 24
        | int(chunk[5]) << 16
        | int(chunk[6]) << 8
        | int(chunk[7])
    )
    block_size = (
        int(chunk[8]) << 24
        | int(chunk[9]) << 16
        | int(chunk[10]) << 8
        | int(chunk[11])
    )
    if block_size == 0 or (uncompressed_size + block_size - 1) // block_size != n_blocks_per_frame:
        return
    position = 12
    first_block = i * n_blocks_per_frame
    for block in range(n_blocks_per_frame):
        if position + 4 > chunk.shape[0]:
            return
        block_starts_out[first_block + block] = position
        compressed_size = (
            int(chunk[position]) << 24
            | int(chunk[position + 1]) << 16
            | int(chunk[position + 2]) << 8
            | int(chunk[position + 3])
        )
        position += 4 + compressed_size
    if position == chunk.shape[0]:
        block_counts_out[i] = n_blocks_per_frame


@njit(cache=True, parallel=True)
def _parse_headers(
    pinned_buffer, chunk_sizes, chunk_offsets, block_starts_out,
    block_counts_out, n_frames, n_blocks_per_frame,
):
    """Parse bitshuffle+LZ4 chunk headers in parallel."""
    for i in prange(n_frames):
        _parse_frame_header(
            pinned_buffer, chunk_sizes, chunk_offsets, block_starts_out,
            block_counts_out, i, n_blocks_per_frame,
        )


# Bounded streaming batches do too little header work to amortize a parallel
# team launch. Compile the identical parser without parallel scheduling there.
@njit(cache=True, nogil=True)
def _parse_headers_serial(
    pinned_buffer, chunk_sizes, chunk_offsets, block_starts_out,
    block_counts_out, n_frames, n_blocks_per_frame,
):
    """Parse bounded batches without parallel team-launch overhead."""
    for i in range(n_frames):
        _parse_frame_header(
            pinned_buffer, chunk_sizes, chunk_offsets, block_starts_out,
            block_counts_out, i, n_blocks_per_frame,
        )
