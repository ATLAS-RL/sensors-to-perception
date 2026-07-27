from odysseus import retry
from odysseus.config import RetryConfig


def test_classify_ssh_drop_is_transient():
    cls, ok, tag = retry.classify(255, "")
    assert cls == retry.CLASS_TRANSIENT_SSH
    assert ok is True
    assert tag == "ssh-drop"


def test_classify_sigkill_is_transient():
    cls, ok, tag = retry.classify(137, "")
    assert cls == retry.CLASS_TRANSIENT_SSH
    assert ok is True
    assert tag == "sigkill"


def test_classify_cuda_oom_log_is_oom_class_and_terminal():
    log = "Traceback...\nRuntimeError: CUDA out of memory. Tried to allocate 2GiB\n"
    cls, ok, tag = retry.classify(1, log)
    assert cls == retry.CLASS_OOM
    # OOM is non-transient by default — retries rarely recover deterministic OOM.
    assert ok is False
    assert tag == "cuda-oom"


def test_classify_torch_oom_log_is_oom_class():
    cls, ok, tag = retry.classify(1, "torch.cuda.OutOfMemoryError: CUDA out of memory")
    assert cls == retry.CLASS_OOM
    assert ok is False
    assert tag in {"cuda-oom", "torch-oom"}


def test_classify_disk_full_log_is_disk_full_class():
    cls, ok, tag = retry.classify(1, "OSError: [Errno 28] No space left on device\n")
    assert cls == retry.CLASS_DISK_FULL
    assert ok is False
    assert tag == "disk-full"


def test_classify_python_traceback_is_code_error():
    log = "Traceback (most recent call last):\n  File 'a.py', line 3\nValueError: bad\n"
    cls, ok, tag = retry.classify(1, log)
    assert cls == retry.CLASS_CODE_ERROR
    assert ok is False
    assert tag == "py-traceback"


def test_classify_connection_refused_is_transient_ssh():
    cls, ok, tag = retry.classify(1, "ssh: connect: Connection refused\n")
    assert cls == retry.CLASS_TRANSIENT_SSH
    assert ok is True
    assert tag == "conn-refused"


def test_classify_unknown_failure_is_unknown_and_terminal():
    cls, ok, tag = retry.classify(1, "AssertionError: values differ\n")
    assert cls == retry.CLASS_UNKNOWN
    assert ok is False
    assert tag == "exit=1"


def test_compute_backoff_is_monotonic():
    cfg = RetryConfig(base_delay_s=10.0, max_delay_s=10_000.0, backoff_factor=2.0, jitter_pct=0.0)
    assert retry.compute_backoff(0, cfg) == 10.0
    assert retry.compute_backoff(1, cfg) == 20.0
    assert retry.compute_backoff(3, cfg) == 80.0


def test_compute_backoff_respects_cap():
    cfg = RetryConfig(base_delay_s=10.0, max_delay_s=50.0, backoff_factor=10.0, jitter_pct=0.0)
    assert retry.compute_backoff(5, cfg) == 50.0


def test_compute_backoff_jitter_within_bounds():
    cfg = RetryConfig(base_delay_s=100.0, max_delay_s=10_000.0, backoff_factor=1.0, jitter_pct=0.2)
    for _ in range(200):
        d = retry.compute_backoff(0, cfg)
        assert 80.0 <= d <= 120.0


def test_next_retry_iso_returns_iso_string():
    s = retry.next_retry_iso(0.0)
    # ISO8601 with tz — parse round-trip
    from datetime import datetime

    datetime.fromisoformat(s)
