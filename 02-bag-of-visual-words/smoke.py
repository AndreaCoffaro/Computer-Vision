from pathlib import Path
from tempfile import TemporaryDirectory
import cv2
import numpy as np
from src.bow import normalize_histogram
from src.features import extract_local_descriptors

with TemporaryDirectory() as tmp:
    path = Path(tmp) / "texture.png"
    img = np.random.default_rng(42).integers(0, 256, (256, 256), dtype=np.uint8)
    assert cv2.imwrite(str(path), img)
    descriptors = extract_local_descriptors(path)
    assert descriptors is not None and np.isfinite(descriptors).all()
assert np.allclose(normalize_histogram(np.array([3., 4.])), [.6, .8])
assert np.array_equal(normalize_histogram(np.zeros(2)), np.zeros(2))
print("OK: descrittori e normalizzazione L2")
