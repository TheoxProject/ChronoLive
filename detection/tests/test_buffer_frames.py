from buffer_frames import FrameBuffer, FramePacket


def frame(sequence: int, size: int = 10) -> FramePacket:
    return FramePacket(
        sequence_id=sequence,
        received_monotonic_ns=sequence * 1_000_000,
        received_wall_time_ns=1_800_000_000_000_000_000 + sequence,
        rotation_degrees=0,
        jpeg_bytes=bytes([sequence % 255]) * size,
    )


def test_prebuffer_keeps_only_latest_frames_and_starts_in_sequence():
    buffer = FrameBuffer(max_buffer_bytes=20_000, prebuffer_frames=5, stop_headroom_bytes=1_000)
    for sequence in range(8):
        assert buffer.push(frame(sequence))

    snapshot = buffer.snapshot()
    assert snapshot["prebuffer_frames"] == 5
    assert snapshot["buffered_frames"] == 5

    start = buffer.start_burst(frame(6))
    assert start["first_sequence"] == 6
    assert start["stored_frames"] == 2
    assert not start["incomplete_at_start"]
    assert buffer.get_next_burst_frame(timeout=0) .sequence_id == 7


def test_burst_retains_already_processed_frames_until_finish():
    buffer = FrameBuffer(max_buffer_bytes=50_000, prebuffer_frames=20, stop_headroom_bytes=1_000)
    for sequence in range(5):
        buffer.push(frame(sequence))

    buffer.start_burst(frame(2))
    first_pending = buffer.get_next_burst_frame(timeout=0)
    second_pending = buffer.get_next_burst_frame(timeout=0)
    assert first_pending.sequence_id == 3
    assert second_pending.sequence_id == 4
    snapshot = buffer.snapshot()
    assert snapshot["burst_frames"] == 3
    assert snapshot["burst_cursor"] == 3
    assert snapshot["buffered_frames"] == 3

    summary = buffer.finish_burst(end_sequence=4)
    assert summary.complete
    assert summary.frame_count == 3
    assert summary.first_sequence == 2
    assert summary.last_sequence == 4
    assert buffer.snapshot()["buffered_frames"] == 0


def test_post_event_frames_are_replayed_after_normal_finish():
    buffer = FrameBuffer(max_buffer_bytes=50_000, prebuffer_frames=20, stop_headroom_bytes=1_000)
    for sequence in range(10):
        buffer.push(frame(sequence))

    buffer.start_burst(frame(2))
    # Consommer les frames jusqu'à la fin détectée, tout en gardant la queue complète.
    for expected in range(3, 6):
        packet = buffer.get_next_burst_frame(timeout=0)
        assert packet.sequence_id == expected

    summary = buffer.finish_burst(end_sequence=5)
    assert summary.complete
    assert summary.frame_count == 4
    snapshot = buffer.snapshot()
    assert snapshot["replay_frames"] == 4
    assert snapshot["buffered_frames"] == 4

    next_idle = buffer.get_idle_candidate(after_sequence=5, timeout=0)
    assert next_idle.sequence_id == 6
    buffer.acknowledge_idle(6)
    next_idle = buffer.get_idle_candidate(after_sequence=7, timeout=0)
    assert next_idle.sequence_id == 8


def test_memory_limit_stops_burst_and_marks_drop():
    buffer = FrameBuffer(max_buffer_bytes=100, prebuffer_frames=10, stop_headroom_bytes=20)
    buffer.push(frame(0, 10))
    buffer.start_burst(frame(0, 10))

    # Le burst accepte jusqu'au seuil (80 octets), puis s'arrête proprement.
    assert buffer.push(frame(1, 20))
    assert buffer.push(frame(2, 20))
    accepted = buffer.push(frame(3, 40))
    assert not accepted

    snapshot = buffer.snapshot()
    assert snapshot["burst_truncated"]
    assert not snapshot["burst_accepting"]
    assert snapshot["frames_dropped_by_buffer"] == 1
    assert snapshot["buffered_bytes"] <= 100
    assert buffer.get_next_burst_frame(timeout=0).sequence_id == 1
    assert buffer.get_next_burst_frame(timeout=0).sequence_id == 2
    assert buffer.burst_needs_forced_finish()

    summary = buffer.finish_burst(end_sequence=2, forced_incomplete=True)
    assert summary is not None
    assert not summary.complete
    assert summary.frame_count == 3


def test_missing_frames_before_trigger_marks_event_incomplete():
    buffer = FrameBuffer(max_buffer_bytes=100_000, prebuffer_frames=20, stop_headroom_bytes=100)
    for sequence in (0, 1, 2, 3):
        buffer.push(frame(sequence))
    # Simule une lacune de réception/buffer après le déclenchement.
    buffer._latest_received_sequence = 5
    start = buffer.start_burst(frame(2))
    assert start["incomplete_at_start"]
    assert not buffer.burst_accepting


def test_rotation_byte_270_wrap_is_restored_by_receiver_decoder():
    from camera_receiver import decode_rotation_byte

    assert decode_rotation_byte(0) == 0
    assert decode_rotation_byte(90) == 90
    assert decode_rotation_byte(180) == 180
    assert decode_rotation_byte(14) == 270
    assert decode_rotation_byte(45) is None


def test_prebuffer_honors_time_window_as_well_as_frame_limit():
    buffer = FrameBuffer(
        max_buffer_bytes=100_000,
        prebuffer_frames=20,
        prebuffer_seconds=2.0,
        stop_headroom_bytes=100,
    )
    for sequence, time_seconds in enumerate((0.0, 1.0, 2.1, 2.2)):
        packet = FramePacket(
            sequence_id=sequence,
            received_monotonic_ns=int(time_seconds * 1_000_000_000),
            received_wall_time_ns=1_800_000_000_000_000_000 + sequence,
            rotation_degrees=0,
            jpeg_bytes=b"x" * 10,
        )
        buffer.push(packet)

    assert buffer.snapshot()["prebuffer_frames"] == 3
    started = buffer.start_burst(frame(1))
    assert started["stored_frames"] == 3
    assert not started["incomplete_at_start"]


def test_burst_keeps_every_frame_from_trigger_in_order_including_new_arrivals():
    buffer = FrameBuffer(
        max_buffer_bytes=50_000,
        prebuffer_frames=20,
        stop_headroom_bytes=1_000,
    )
    for sequence in range(5):
        assert buffer.push(frame(sequence))

    started = buffer.start_burst(frame(2))
    assert started["first_sequence"] == 2
    assert started["stored_frames"] == 3
    assert not started["incomplete_at_start"]

    observed = [buffer.get_next_burst_frame(timeout=0).sequence_id for _ in range(2)]
    assert observed == [3, 4]

    assert buffer.push(frame(5))
    assert buffer.push(frame(6))
    observed.extend(
        buffer.get_next_burst_frame(timeout=0).sequence_id
        for _ in range(2)
    )
    assert observed == [3, 4, 5, 6]

    summary = buffer.finish_burst(end_sequence=6)
    assert summary is not None
    assert summary.complete
    assert summary.first_sequence == 2
    assert summary.last_sequence == 6
    assert summary.frame_count == 5
    assert summary.jpeg_bytes == 50


def test_memory_threshold_accounts_for_all_retained_jpegs():
    buffer = FrameBuffer(
        max_buffer_bytes=100,
        prebuffer_frames=10,
        stop_headroom_bytes=10,
    )
    assert buffer.push(frame(0, 10))
    buffer.start_burst(frame(0, 10))
    assert buffer.push(frame(1, 30))
    assert buffer.push(frame(2, 30))
    assert buffer.snapshot()["buffered_bytes"] == 70

    # Le prochain JPEG ferait dépasser le seuil de sécurité de 90 octets.
    assert not buffer.push(frame(3, 21))
    snapshot = buffer.snapshot()
    assert snapshot["buffered_bytes"] == 70
    assert snapshot["buffered_bytes"] <= snapshot["buffer_limit_mib"] * 1024 * 1024
    assert snapshot["burst_truncated"]


def test_starting_new_burst_clears_previous_event_warning():
    buffer = FrameBuffer(
        max_buffer_bytes=50_000,
        prebuffer_frames=20,
        stop_headroom_bytes=1_000,
    )
    for sequence in range(4):
        buffer.push(frame(sequence))
    buffer.start_burst(frame(1))
    while buffer.get_next_burst_frame(timeout=0) is not None:
        pass
    summary = buffer.finish_burst(end_sequence=3, forced_incomplete=True)
    assert summary is not None
    assert not summary.complete
    assert buffer.snapshot()["last_event_reason"]

    for sequence in range(4, 7):
        buffer.push(frame(sequence))
    buffer.start_burst(frame(5))
    snapshot = buffer.snapshot()
    assert snapshot["last_event_state"] == "Burst en cours"
    assert snapshot["last_event_reason"] == ""
