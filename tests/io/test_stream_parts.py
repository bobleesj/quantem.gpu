"""Whole encoded chunks saved as parts cut across scans, and a scan opened again from its parts."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
if not cp.cuda.runtime.getDeviceCount():
    pytest.skip("needs a CUDA device", allow_module_level=True)

from quantem.gpu import io
from quantem.gpu.io.parts import chunks_of, dataset_of

CHUNK = 512


def static_scan(tmp_path, seed):
    """A 2 x CHUNK scan encoded via static io.load (two whole chunks), and its counts."""
    counts = np.random.default_rng(seed).integers(0, 4096, (2, CHUNK, 12, 12), dtype=np.uint16)
    source = tmp_path / f"scan_{seed}.npy"
    np.save(source, counts)
    dataset = io.load(source, device="cuda:0", hot_pixel_correction="none", verbose=False)
    dataset.metadata["series"] = f"series_{seed}"
    assert [chunk.scans for chunk in dataset.data.chunks] == [CHUNK, CHUNK]
    return dataset, counts.reshape(2 * CHUNK, 12, 12)


def test_a_part_cut_across_two_scans_is_an_ordinary_file_and_the_scan_opens_from_its_parts(tmp_path):
    (one, counts_one), (two, counts_two) = static_scan(tmp_path, 1), static_scan(tmp_path, 2)
    parts = [
        dataset_of(chunks_of(one.data, 0, CHUNK), (1, CHUNK), like=one, metadata={"first_index": 0}),
        dataset_of(chunks_of(one.data, CHUNK, 2 * CHUNK) + chunks_of(two.data, 0, CHUNK), (1, 2 * CHUNK), like=one,
                   metadata={"first_index": CHUNK}),
        dataset_of(chunks_of(two.data, CHUNK, 2 * CHUNK), (1, CHUNK), like=two, metadata={"first_index": 3 * CHUNK}),
    ]
    for number, part in enumerate(parts):
        io.save(tmp_path / f"part-{number}.qem", part, verbose=False)
    one.data.release(), two.data.release()          # original scans released: the parts are on disk
    del parts
    loaded = [io.load(tmp_path / f"part-{number}.qem", device="cuda:0", hot_pixel_correction="none", verbose=False)
              for number in range(3)]
    assert [tuple(part.shape) for part in loaded] == [(1, CHUNK, 12, 12), (1, 2 * CHUNK, 12, 12), (1, CHUNK, 12, 12)]
    assert loaded[1].metadata["first_index"] == CHUNK
    np.testing.assert_array_equal(loaded[1].data.decode_scan_range_device(CHUNK - 3, CHUNK + 3).get(),
                                  np.concatenate([counts_one[-3:], counts_two[:3]]))
    second = dataset_of(chunks_of(loaded[1].data, CHUNK, 2 * CHUNK) + chunks_of(loaded[2].data, 0, CHUNK), (2, CHUNK),
                        like=loaded[1], metadata={"series": "series_2"})
    assert tuple(second.shape) == (2, CHUNK, 12, 12) and second.metadata["series"] == "series_2"
    np.testing.assert_array_equal(second.data.decode_scan_range_device(0, 2 * CHUNK).get(), counts_two)


def test_a_chunk_is_never_split(tmp_path):
    dataset, _ = static_scan(tmp_path, 3)
    with pytest.raises(ValueError, match="whole chunks"):
        chunks_of(dataset.data, 10, CHUNK)
    with pytest.raises(ValueError, match="needs"):
        dataset_of(chunks_of(dataset.data, 0, CHUNK), (2, CHUNK), like=dataset)


def _streamed(seed):
    """A 2 x CHUNK scan received in two live batches via live4d.streaming.LiveEncoder."""
    LiveEncoder = pytest.importorskip("live4d.streaming").LiveEncoder
    chunk = LiveEncoder.CHUNK_PATTERNS
    counts = np.random.default_rng(seed).integers(0, 4096, (2 * chunk, 12, 12), dtype=np.uint16)
    encoder = LiveEncoder((2, chunk), (12, 12), device="cuda:0", metadata={"series": f"series_{seed}"})
    for first in (0, chunk):
        encoder.add(first, cp.asarray(counts[first:first + chunk]))
    return encoder, counts, chunk


def test_the_live_image_keeps_its_rows_when_earlier_scans_leave_the_device():
    encoder, counts, chunk = _streamed(4)
    mask = np.ones((12, 12), bool)
    session = encoder.detector_session()
    try:
        first = session.masked_sum(mask).copy()            # both chunks summed while they are on the device
        encoder.source.release_scans_before(chunk)         # the first chunk's part is on disk: it leaves
        again = session.masked_sum(mask)
        np.testing.assert_array_equal(again, first)        # nothing new arrived: the image as it was
        assert np.isnan(session.frame(3)).all()             # its pattern is on disk, not on the device
        np.testing.assert_array_equal(session.frame(chunk + 3), counts[chunk + 3].astype(np.float32))
    finally:
        session.close()
    np.testing.assert_array_equal(first.reshape(-1), counts.reshape(2 * chunk, -1).sum(axis=1).astype(np.float32))


def test_a_live_image_begun_after_a_release_shows_what_is_still_on_the_device():
    LiveEncoder = pytest.importorskip("live4d.streaming").LiveEncoder
    chunk = LiveEncoder.CHUNK_PATTERNS
    counts = np.random.default_rng(5).integers(0, 4096, (3 * chunk, 12, 12), dtype=np.uint16)
    encoder = LiveEncoder((3, chunk), (12, 12), device="cuda:0")
    for first in (0, chunk):
        encoder.add(first, cp.asarray(counts[first:first + chunk]))
    encoder.source.release_scans_before(chunk)
    session = encoder.detector_session()
    try:
        encoder.add(2 * chunk, cp.asarray(counts[2 * chunk:]))
        image = session.masked_sum(np.ones((12, 12), bool)).reshape(-1)
    finally:
        session.close()
    sums = counts.reshape(3 * chunk, -1).sum(axis=1).astype(np.float32)
    assert np.isnan(image[:chunk]).all()                   # released before anything looked: not a number, not zero
    np.testing.assert_array_equal(image[chunk:], sums[chunk:])
