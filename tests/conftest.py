import pytest
import structlog


@pytest.fixture(autouse=True)
def _reset_structlog():
    """cli.main() points structlog at the stderr of the test calling it, which
    pytest closes afterwards; later tests would then fail on their first log line."""
    yield
    structlog.reset_defaults()
