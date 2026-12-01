import numpy as np
import pytest


class SyntheticDepth:
    """Stand-in returning a raw relative-depth field from the blue input plane."""

    def infer_image(self, bgr):
        return bgr[:, :, 0].astype(np.float32)


@pytest.fixture
def depth():
    return SyntheticDepth()


@pytest.fixture
def image():
    bgr = np.full((45, 28, 3), 240, np.uint8)
    bgr[5:40, 6:23] = [30, 50, 180]
    return bgr


@pytest.fixture(autouse=True, scope="session")
def local_caches(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        cache = tmp_path_factory.mktemp("caches")
        patch.setenv("KERAS_HOME", str(cache / "keras"))
        patch.setenv("MPLCONFIGDIR", str(cache / "matplotlib"))
        yield
