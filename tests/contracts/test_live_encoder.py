"""A live virtual detector must agree before and after ANS block completion."""

import threading

import numpy as np
import pytest

from quantem.gpu.streaming import LiveEncoder


def test_partial_scan_and_detector_changes_preserve_every_arrived_count():
    cp = pytest.importorskip("cupy")
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip("CUDA hardware required")
    raw = (cp.arange(96 * 96 * 16 * 16, dtype=cp.uint32) % 65536).astype(cp.uint16).reshape(-1, 16, 16)
    live = LiveEncoder((96, 96), (16, 16))
    session = live.detector_session()
    try:
        for count in (128, 4096, 4352, 9216):
            live.add(live.received, raw[live.received:count].copy())
            for offset in (0, 1):
                mask = (np.indices((16, 16)).sum(0) + offset) % 3 == 0
                image = session.masked_sum(mask).reshape(-1)
                expected = raw[:count, cp.asarray(mask)].sum(1, dtype=cp.uint64).astype(cp.float32).get()
                np.testing.assert_array_equal(image[:count], expected)
                assert np.isnan(image[count:]).all()
                np.testing.assert_array_equal(session.masked_sum(mask).reshape(-1), image)
                frozen = image.copy()
                session.masked_sum(~mask)
                np.testing.assert_array_equal(image, frozen)
            np.testing.assert_array_equal(session.frame(count - 1), raw[count - 1].get())
            expected_mean = (raw[:count].sum(0, dtype=cp.uint64).astype(cp.float64) / count).astype(cp.float32).get()
            np.testing.assert_array_equal(session.mean_pattern(), expected_mean)
            if count < live.total:
                assert np.isnan(session.frame(count)).all()
        dataset = live.finish()
        np.testing.assert_array_equal(dataset.data.decode_scan_range_device(0, live.total).get(), raw.get())
    finally:
        session.close()
        live.release()


def test_borrowed_tail_survives_append_and_compression_rollover():
    """A held preview prefix stays exact while the receiver advances to a new block."""
    cp = pytest.importorskip("cupy")
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip("CUDA hardware required")
    raw = (cp.arange(4352 * 8 * 8, dtype=cp.uint32) % 65536).astype(cp.uint16).reshape(-1, 8, 8)
    live = LiveEncoder((16, 512), (8, 8))
    session = live.detector_session()
    mask = np.indices((8, 8)).sum(0) % 3 == 0
    try:
        live.add(0, raw[:128].copy())
        first_image = session.masked_sum(mask)
        frozen_image, borrowed = first_image.copy(), session.tail
        for count in (256, 4352):
            live.add(live.received, raw[live.received:count].copy())
            assert bool(cp.array_equal(borrowed, raw[:128]))
            image = session.masked_sum(mask).reshape(-1)
            expected = raw[:count, cp.asarray(mask)].sum(1, dtype=cp.uint64).astype(cp.float32).get()
            np.testing.assert_array_equal(image[:count], expected)
            assert np.isnan(image[count:]).all()
            np.testing.assert_array_equal(session.frame(count - 1), raw[count - 1].get())
            np.testing.assert_array_equal(first_image, frozen_image)
    finally:
        session.close()
        live.release()


def test_unchanged_aperture_uses_indexes_when_counts_cross_ans_boundary(monkeypatch):
    from quantem.gpu.resident.cuda.counts import StreamedCounts

    cp = pytest.importorskip("cupy")
    raw = cp.full((4608, 32, 32), 65535, cp.uint16)
    raw[:, ::3, ::3] = 17
    flags = np.zeros((32, 32), np.uint32)
    flags[0, 0] = 1
    live = LiveEncoder((9, 512), (32, 32), pixel_mask=flags, hot_pixel_correction="none")
    session = live.detector_session()
    decode, ranges = StreamedCounts.decode_scan_range_device, []

    def tracked_decode(self, first, stop, **kwargs):
        ranges.append((first, stop))
        return decode(self, first, stop, **kwargs)

    monkeypatch.setattr(StreamedCounts, "decode_scan_range_device", tracked_decode)
    mask = np.ones((32, 32), bool)
    first_image = None
    try:
        for count in (128, 4096, 4352, 4608):
            live.add(live.received, raw[live.received:count].copy())
            image = session.masked_sum(mask).reshape(-1)
            expected = raw[:count, cp.asarray(flags == 0)].sum(1, dtype=cp.uint64).astype(cp.float32).get()
            np.testing.assert_array_equal(image[:count], expected)
            assert np.isnan(image[count:]).all()
            if first_image is None:
                first_image = image
                frozen = image.copy()
            np.testing.assert_array_equal(first_image, frozen)
        # Encoded progress must not expand the new interval into dense batches.
        assert ranges == []
        # Keep the flagged pixel selected as a residual, then restore the full
        # aperture so both signed corrections preserve detector validity.
        mask[:, 1:16] = False
        expected = raw[:, cp.asarray(mask & (flags == 0))].sum(1, dtype=cp.uint64).astype(cp.float32).get()
        np.testing.assert_array_equal(session.masked_sum(mask).reshape(-1), expected)
        mask[:] = True
        expected = raw[:, cp.asarray(flags == 0)].sum(1, dtype=cp.uint64).astype(cp.float32).get()
        np.testing.assert_array_equal(session.masked_sum(mask).reshape(-1), expected)
        assert ranges == []
    finally:
        session.close()
        live.release()


def test_live_detector_queries_only_newly_encoded_chunks_for_a_stable_mask(monkeypatch):
    cp = pytest.importorskip("cupy")
    from quantem.gpu.streaming import preview

    live = LiveEncoder((32, 512), (8, 8))
    raw = cp.arange(live.total * 64, dtype=cp.uint32).astype(cp.uint16).reshape(-1, 8, 8)
    mask = np.indices((8, 8)).sum(axis=0) > 4
    prepared_sizes = []
    prepare = preview.prepare

    def record_size(source):
        prepared_sizes.append(source.shape[1])
        return prepare(source)

    monkeypatch.setattr(preview, "prepare", record_size)
    session = live.detector_session()
    try:
        for end in (128, 4096, 4300, 8192, 16384):
            live.add(live.received, raw[live.received:end].copy())
            image = session.masked_sum(mask).reshape(-1)
            expected = raw[:end, cp.asarray(mask)].sum(1, dtype=cp.uint64).astype(cp.float32).get()
            np.testing.assert_array_equal(image[:end], expected)
            assert np.isnan(image[end:]).all()
        assert prepared_sizes == [4096, 4096, 8192]
        image = session.masked_sum(~mask).reshape(-1)
        expected = raw[:, cp.asarray(~mask)].sum(1, dtype=cp.uint64).astype(cp.float32).get()
        np.testing.assert_array_equal(image, expected)
        assert prepared_sizes[-1] == live.total
    finally:
        session.close()
        live.release()


def test_failed_encoded_refresh_preserves_previous_image_and_can_retry(monkeypatch):
    cp = pytest.importorskip("cupy")
    raw = (cp.arange(4608 * 16 * 16, dtype=cp.uint32) % 65536).astype(cp.uint16).reshape(-1, 16, 16)
    live = LiveEncoder((9, 512), (16, 16))
    session = live.detector_session()
    mask = np.indices((16, 16)).sum(0) % 3 != 0
    try:
        live.add(0, raw[:128].copy())
        previous = session.masked_sum(mask)
        frozen = previous.copy()
        live.add(128, raw[128:].copy())
        encoded_session = session._encoded_session

        def unavailable():
            raise RuntimeError("simulated interrupted detector query")

        monkeypatch.setattr(session, "_encoded_session", unavailable)
        with pytest.raises(RuntimeError, match="interrupted detector query"):
            session.masked_sum(mask)
        np.testing.assert_array_equal(previous, frozen)
        assert session.last_received == 128
        monkeypatch.setattr(session, "_encoded_session", encoded_session)
        image = session.masked_sum(mask)
        expected = raw[:, cp.asarray(mask)].sum(1, dtype=cp.uint64).astype(cp.float32).get()
        np.testing.assert_array_equal(image.reshape(-1), expected)
        assert session.masked_sum(mask) is image
        np.testing.assert_array_equal(previous, frozen)
    finally:
        session.close()
        live.release()


def test_selected_frame_does_not_wait_for_a_virtual_image(monkeypatch):
    """A DP drag can read both compressed and arriving frames during a BF update."""
    cp = pytest.importorskip("cupy")
    raw = cp.arange(4352 * 8 * 8, dtype=cp.uint32).astype(cp.uint16).reshape(-1, 8, 8)
    live = LiveEncoder((16, 512), (8, 8))
    live.add(0, raw.copy())
    session = live.detector_session()
    entered, resume = threading.Event(), threading.Event()
    snapshot, errors = session._snapshot, []

    def paused_snapshot():
        snapshot()
        entered.set()
        assert resume.wait(5)

    def virtual_image():
        try:
            session.masked_sum(np.ones((8, 8), bool))
        except Exception as error:
            errors.append(error)

    monkeypatch.setattr(session, "_snapshot", paused_snapshot)
    worker = threading.Thread(target=virtual_image, daemon=True)
    worker.start()
    try:
        assert entered.wait(5)
        for index in (100, 4200):
            np.testing.assert_array_equal(session.frame(index), raw[index].get())
        assert not resume.is_set() and worker.is_alive()
    finally:
        resume.set()
        worker.join(timeout=5)
        session.close()
        live.release()
    assert not worker.is_alive() and not errors


def test_flagged_pixels_are_filled_when_no_mask_is_announced():
    """2026-11-16: the ARINA stream announced no pixel mask; pixels at 65535 in every pattern are filled as if it had."""
    cp = pytest.importorskip("cupy")
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip("CUDA hardware required")
    raw = cp.full((64 * 64, 16, 16), 7, dtype=cp.uint16)
    raw[:, 5, 6] = 65535                                  # flagged in every pattern
    raw[3, 9, 9] = 65535                                  # one bright pattern at one pixel: not a flag
    live = LiveEncoder((64, 64), (16, 16))
    try:
        live.add(0, raw.copy())
        assert live.pixel_mask is not None and live.pixel_mask.sum() == 1 and live.pixel_mask[5, 6]
        assert "no mask announced" in live.metadata["pixel_mask_source"]
        decoded = live.finish().data.decode_scan_range_device(0, live.total).get()
        assert (decoded[:, 5, 6] == 7).all()                # the 3 x 3 median of its neighbours
        assert decoded[3, 9, 9] == 65535                    # left as measured
    finally:
        live.release()


def test_mean_pattern_uses_detector_total_without_decoding_encoded_chunks(monkeypatch):
    """mean_pattern() runs in O(1) over encoded chunks + tail without decoding encoded payloads."""
    from quantem.gpu.resident.cuda.counts import StreamedCounts

    cp = pytest.importorskip("cupy")
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip("CUDA hardware required")
    raw = (cp.arange(4608 * 16 * 16, dtype=cp.uint32) % 65536).astype(cp.uint16).reshape(-1, 16, 16)
    flags = np.zeros((16, 16), np.uint32)
    flags[1, 2] = 1
    live = LiveEncoder((9, 512), (16, 16), pixel_mask=flags, hot_pixel_correction="none")
    session = live.detector_session()
    decoded_ranges = []
    orig_decode = StreamedCounts.decode_scan_range_device

    def tracked_decode(self, first, stop, **kwargs):
        decoded_ranges.append((first, stop))
        return orig_decode(self, first, stop, **kwargs)

    monkeypatch.setattr(StreamedCounts, "decode_scan_range_device", tracked_decode)
    try:
        for count in (128, 4096, 4352):
            live.add(live.received, raw[live.received:count].copy())
            got = session.mean_pattern()
            expected = (
                (raw[:count].sum(0, dtype=cp.uint64) * cp.asarray(flags == 0)).astype(cp.float64) / count
            ).astype(cp.float32).get()
            np.testing.assert_array_equal(got, expected)
        assert decoded_ranges == []
    finally:
        session.close()
        live.release()


def test_chunk_encode_does_not_hold_live_lock_against_concurrent_readers(monkeypatch):
    """Concurrent preview reads can acquire live.lock while a full chunk is ANS encoding."""
    from quantem.gpu.resident.cuda.counts import StreamedCounts

    cp = pytest.importorskip("cupy")
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip("CUDA hardware required")
    raw = (cp.arange(4352 * 8 * 8, dtype=cp.uint32) % 65536).astype(cp.uint16).reshape(-1, 8, 8)
    live = LiveEncoder((16, 512), (8, 8))
    live.add(0, raw[:256].copy())
    session = live.detector_session()
    in_encode, release_encode = threading.Event(), threading.Event()
    orig_append = StreamedCounts.append
    errors = []

    def paused_append(self, batch):
        in_encode.set()
        assert release_encode.wait(5)
        return orig_append(self, batch)

    def producer():
        try:
            live.add(256, raw[256:4352].copy())
        except Exception as exc:
            errors.append(exc)

    monkeypatch.setattr(StreamedCounts, "append", paused_append)
    worker = threading.Thread(target=producer, daemon=True)
    worker.start()
    try:
        assert in_encode.wait(5)
        # While chunk encode is paused, readers can snapshot and read arrived frames without blocking.
        snap = live.memory_snapshot()
        assert snap["received"] == 256
        np.testing.assert_array_equal(session.frame(100), raw[100].get())
        assert worker.is_alive()
    finally:
        release_encode.set()
        worker.join(timeout=5)
        session.close()
        live.release()
    assert not worker.is_alive() and not errors


def test_tail_masked_sum_reuses_cached_compute_and_mask_indices():
    """Repeated tail polls reuse the CudaKernelCompute instance and uploaded GPU mask indices."""
    cp = pytest.importorskip("cupy")
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip("CUDA hardware required")
    raw = (cp.arange(512 * 16 * 16, dtype=cp.uint32) % 65536).astype(cp.uint16).reshape(-1, 16, 16)
    live = LiveEncoder((8, 64), (16, 16))
    session = live.detector_session()
    mask = np.indices((16, 16)).sum(0) % 2 == 0
    try:
        live.add(0, raw[:128].copy())
        _ = session.masked_sum(mask)
        first_compute = session._tail_compute
        assert first_compute is not None and len(session._tail_mask_indices) == 1
        live.add(128, raw[128:256].copy())
        image = session.masked_sum(mask).reshape(-1)
        assert session._tail_compute is first_compute
        assert len(session._tail_mask_indices) == 1
        expected = raw[:256, cp.asarray(mask)].sum(1, dtype=cp.uint64).astype(cp.float32).get()
        np.testing.assert_array_equal(image[:256], expected)
    finally:
        session.close()
        live.release()
