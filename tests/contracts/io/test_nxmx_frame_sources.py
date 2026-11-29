"""DECTRIS-DAQ (NXmx) masters reach the GPU chunk reader through their virtual dataset."""

import h5py
import numpy as np
import pytest

from quantem.gpu.formats.hdf5.frames import (
    frame_datasets,
    is_bitshuffle_frame_dataset,
    master_frame_sources,
)

hdf5plugin = pytest.importorskip("hdf5plugin")


def _write_daq_master(tmp_path, frames, splits, *, extra_source_frames=0):
    """Write ``frames`` as single-channel bitshuffle chunk files mapped by a virtual master.

    ``extra_source_frames`` appends unmapped frames to the last file, as an
    acquisition stopped before its last file filled.
    """
    stack = frames[:, None]
    layout = h5py.VirtualLayout(shape=stack.shape, dtype=stack.dtype)
    for index, (first, stop) in enumerate(zip(splits[:-1], splits[1:]), start=1):
        part = stack[first:stop]
        if index == len(splits) - 1 and extra_source_frames:
            part = np.concatenate([part, np.zeros((extra_source_frames, *part.shape[1:]), part.dtype)])
        name = f"daq_data_{index:06d}.h5"
        with h5py.File(tmp_path / name, "w") as handle:
            handle.create_dataset("entry/data/data", data=part, chunks=(1, 1, *part.shape[2:]),
                                  **hdf5plugin.Bitshuffle(cname="lz4"))
        layout[first:stop] = h5py.VirtualSource(name, "entry/data/data", shape=part.shape)[: stop - first]
    master = tmp_path / "daq_master.h5"
    with h5py.File(master, "w") as handle:
        handle["entry/definition"] = b"NXmx"
        handle["entry/data/channel"] = np.array([b"threshold_1"])
        handle.require_group("entry/data").create_virtual_dataset("data", layout)
    return master


@pytest.fixture
def frames():
    rng = np.random.default_rng(7)
    return rng.poisson(3.0, size=(10, 8, 6)).astype(np.uint16)


def _frame_bytes(info, index):
    offset, size = (int(value) for value in info["chunk_infos"][index])
    with open(info["path"], "rb") as handle:
        handle.seek(offset)
        return handle.read(size)


@pytest.mark.parametrize("extra", [0, 3])
def test_virtual_master_indexes_the_chunks_of_its_source_files(tmp_path, frames, monkeypatch, extra):
    """Each mapped file contributes its own frame chunks, in virtual frame order."""
    monkeypatch.setenv("QUANTEM_GPU_HDF5_FRAME_SOURCE_CACHE_DIR", str(tmp_path / "cache"))
    master = _write_daq_master(tmp_path, frames, [0, 4, 10], extra_source_frames=extra)

    infos = master_frame_sources(str(master))

    assert [info["n_frames"] for info in infos] == [4, 6]
    assert all(info["frame_shape"] == (8, 6) for info in infos)
    assert [len(info["chunk_infos"]) for info in infos] == [4, 6]
    # The indexed bytes are the stored chunks of the frames they claim to be.
    for info, first in zip(infos, [0, 4]):
        with h5py.File(info["path"], "r") as handle:
            dataset = handle[info["dataset_path"]]
            for local in range(info["n_frames"]):
                assert _frame_bytes(info, local) == dataset.id.read_direct_chunk((local, 0, 0, 0))[1]
                assert np.array_equal(dataset[local, 0], frames[first + local])
    # A fresh process reads the same index back from the disk cache.
    from quantem.gpu.formats.hdf5 import frames as frame_module
    frame_module._MASTER_FRAME_SOURCE_CACHE.clear()
    cached = master_frame_sources(str(master))
    assert [info["path"] for info in cached] == [info["path"] for info in infos]
    for left, right in zip(cached, infos):
        np.testing.assert_array_equal(left["chunk_infos"], right["chunk_infos"])


def test_virtual_bitshuffle_master_selects_the_gpu_reader(tmp_path, frames):
    master = _write_daq_master(tmp_path, frames, [0, 4, 10])
    with h5py.File(master, "r") as handle:
        dataset = handle["entry/data/data"]
        assert is_bitshuffle_frame_dataset(dataset)
        parts = frame_datasets(dataset)
    assert [(part.first, part.stop) for part in parts] == [(0, 4), (0, 6)]


def _write_whole_source_map_master(tmp_path, frames, splits):
    """Map each chunk file as a whole source dataset with no recorded extent, as DECTRIS-DAQ writes it."""
    stack = frames[:, None]
    dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
    for index, (first, stop) in enumerate(zip(splits[:-1], splits[1:]), start=1):
        name = f"whole_data_{index:06d}.h5"
        with h5py.File(tmp_path / name, "w") as handle:
            handle.create_dataset("entry/data/data", data=stack[first:stop], chunks=(1, 1, *stack.shape[2:]),
                                  **hdf5plugin.Bitshuffle(cname="lz4"))
        vspace = h5py.h5s.create_simple(stack.shape)
        vspace.select_hyperslab((first, 0, 0, 0), (stop - first, *stack.shape[1:]))
        # An "all" source selection is stored without its extent; it reads back as a scalar space.
        source_space = h5py.h5s.create_simple((stop - first, *stack.shape[1:]))
        source_space.select_all()
        dcpl.set_virtual(vspace, name.encode(), b"/entry/data/data", source_space)
    master = tmp_path / "whole_master.h5"
    with h5py.File(master, "w") as handle:
        group = handle.require_group("entry/data")
        h5py.h5d.create(group.id, b"data", h5py.h5t.NATIVE_UINT16, h5py.h5s.create_simple(stack.shape), dcpl=dcpl)
    return master


def test_whole_source_maps_resolve_from_the_source_files(tmp_path, frames, monkeypatch):
    """A map that names a whole source dataset takes the frame count from the source file."""
    monkeypatch.setenv("QUANTEM_GPU_HDF5_FRAME_SOURCE_CACHE_DIR", str(tmp_path / "cache"))
    master = _write_whole_source_map_master(tmp_path, frames, [0, 7, 10])
    with h5py.File(master, "r") as handle:
        dataset = handle["entry/data/data"]
        assert dataset.virtual_sources()[0].src_space.get_select_type() == h5py.h5s.SEL_ALL
        np.testing.assert_array_equal(dataset[:, 0], frames)
        assert [(part.first, part.stop) for part in frame_datasets(dataset)] == [(0, 7), (0, 3)]
        assert is_bitshuffle_frame_dataset(dataset)
    infos = master_frame_sources(str(master))
    assert [info["n_frames"] for info in infos] == [7, 3]


def test_virtual_master_of_uncompressed_files_keeps_the_hdf5_reader(tmp_path, frames):
    """Without bitshuffle chunks the GPU decoder has nothing to read; HDF5 decodes instead."""
    layout = h5py.VirtualLayout(shape=(10, 1, 8, 6), dtype=np.uint16)
    with h5py.File(tmp_path / "plain_data_000001.h5", "w") as handle:
        handle["entry/data/data"] = frames[:, None]
    layout[:] = h5py.VirtualSource("plain_data_000001.h5", "entry/data/data", shape=(10, 1, 8, 6))
    with h5py.File(tmp_path / "plain_master.h5", "w") as handle:
        handle.require_group("entry/data").create_virtual_dataset("data", layout)
        assert not is_bitshuffle_frame_dataset(handle["entry/data/data"])


def test_virtual_map_of_partial_frames_is_rejected(tmp_path, frames):
    """A map that splits frames is not a frame stack the chunk reader can index."""
    layout = h5py.VirtualLayout(shape=(10, 1, 8, 6), dtype=np.uint16)
    with h5py.File(tmp_path / "half_data_000001.h5", "w") as handle:
        handle["entry/data/data"] = frames[:, None]
    layout[:, :, :4] = h5py.VirtualSource("half_data_000001.h5", "entry/data/data", shape=(10, 1, 8, 6))[:, :, :4]
    with h5py.File(tmp_path / "half_master.h5", "w") as handle:
        handle.require_group("entry/data").create_virtual_dataset("data", layout)
        dataset = handle["entry/data/data"]
        with pytest.raises(ValueError, match="partial frames"):
            frame_datasets(dataset)
        assert not is_bitshuffle_frame_dataset(dataset)
