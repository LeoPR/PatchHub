import numpy as np
import pytest

from patchhub.resize import ImageResizer, ResizedDataset  # type: ignore


class FakeDataset:
    """Dataset mínimo que retorna (image, label). image como numpy uint8 HWC ou HxW."""
    def __init__(self, images, labels):
        self._images = list(images)
        self._labels = list(labels)

    def __len__(self):
        return len(self._images)

    def __getitem__(self, idx):
        return (self._images[idx], self._labels[idx])


def test_resize_absolute_rgb_numpy():
    # RGB 10x20 -> resize para 5x10 (HxW)
    img = np.zeros((10, 20, 3), dtype=np.uint8)
    out = ImageResizer.resize(img, "p:5x10", mode="NEAREST_EXACT", output_format="numpy")
    assert out.shape == (5, 10, 3)
    assert out.dtype == np.float32

def test_resize_ratio_r_multiplier_grayscale():
    # grayscale 8x8 -> r:2 -> multiplier -> 16x16
    img = np.arange(64, dtype=np.uint8).reshape((8, 8))
    out = ImageResizer.resize(img, "r:2", mode="BILINEAR", output_format="numpy")
    assert out.shape == (16, 16)
    assert out.dtype == np.float32

def test_resize_integer_divides_default_div():
    # grayscale 20x10 -> integer 2 with default ratio_mode='div' -> 10x5
    img = np.zeros((20, 10), dtype=np.uint8)
    out = ImageResizer.resize(img, 2, mode="NEAREST", output_format="numpy")
    assert out.shape == (10, 5)

def test_resized_dataset_cache_and_shared_cache_behavior():
    imgs = [
        np.full((8, 8, 3), 0, dtype=np.uint8),
        np.full((8, 8, 3), 255, dtype=np.uint8),
    ]
    labels = [0, 1]
    base = FakeDataset(imgs, labels)

    # local cache
    rd = ResizedDataset(base, size_spec="p:4x4", cache=True, share_cache_with_base=False, output_format="numpy")
    item_a = rd[0]
    item_b = rd[0]
    # image object identity should be same because cached
    assert item_a[0] is item_b[0]

    # shared cache opt-in should create attribute on underlying dataset
    rd_shared = ResizedDataset(base, size_spec="p:3x3", cache=True, share_cache_with_base=True, output_format="numpy")
    _ = rd_shared[1]
    assert hasattr(base, "_patchkit_resize_cache")
    shared = getattr(base, "_patchkit_resize_cache")
    found = False
    for k in shared.keys():
        # key structure (size_sig, mode, ratio_mode, base_idx)
        if isinstance(k, tuple) and k[3] == 1:
            found = True
            break
    assert found, "esperava entrada no cache compartilhado para índice base 1"

if __name__ == "__main__":
    pytest.main([__file__])