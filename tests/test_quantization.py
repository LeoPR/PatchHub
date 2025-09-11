import os
import sys
import numpy as np
import pytest

# Permite executar os testes sem instalar o pacote (assume layout src/patchhub)
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from patchhub.quantization import ImageQuantizer, QuantizedDataset  # type: ignore


class FakeDataset:
    """Dataset mínimo que retorna (image, label). image como numpy uint8 HWC."""
    def __init__(self, images, labels):
        self._images = list(images)
        self._labels = list(labels)

    def __len__(self):
        return len(self._images)

    def __getitem__(self, idx):
        return (self._images[idx], self._labels[idx])


def test_to_grayscale_numpy():
    # 2x2 image with RGB uint8 values: red, green, blue, white
    img = np.array([[[255, 0, 0], [0, 255, 0]], [[0, 0, 255], [255, 255, 255]]], dtype=np.uint8)
    out = ImageQuantizer.to_grayscale(img, output_format="numpy")
    # Expected luminance approx: red ~0.2989, green ~0.5870, blue ~0.1140, white 1.0
    expected = np.array([[0.2989, 0.5870], [0.1140, 1.0]], dtype=np.float32)
    assert out.shape == expected.shape
    np.testing.assert_allclose(out, expected, atol=2e-3)


def test_rgb_to_bgr_numpy():
    img = np.zeros((1, 2, 3), dtype=np.uint8)
    # pixel A = [R=10,G=20,B=30], pixel B = [R=40,G=50,B=60]
    img[0, 0] = [10, 20, 30]
    img[0, 1] = [40, 50, 60]
    out = ImageQuantizer.rgb_to_bgr(img, output_format="numpy")
    # channels should be swapped R<->B
    assert out.shape == img.shape
    np.testing.assert_allclose((out * 255).round().astype(np.uint8), img[:, :, ::-1])


def test_bit_depth_reduction_and_reduce_colors():
    # single pixel with channels 0, 128, 255
    img = np.array([[[0, 128, 255]]], dtype=np.uint8)
    out_bits1 = ImageQuantizer.bit_depth_reduction(img, bits=1, output_format="numpy")
    # bits=1 should produce only two levels (0 or 1 normalized)
    unique = np.unique(out_bits1.round().astype(np.float32))
    assert set(unique.tolist()).issubset({0.0, 1.0})

    # reduce_colors_by_levels with 2 levels per channel -> similar effect
    out_levels2 = ImageQuantizer.reduce_colors_by_levels(img, n_levels_per_channel=2, output_format="numpy")
    unique2 = np.unique(out_levels2.round().astype(np.float32))
    assert set(unique2.tolist()).issubset({0.0, 1.0})


def test_to_binary_threshold():
    # single-channel luminance-like image
    img = np.array([[200, 100]], dtype=np.uint8)  # values ~0.78 and ~0.39
    out = ImageQuantizer.to_binary(img, threshold=0.5, output_format="numpy")
    # expected [1,0]
    assert out.shape == img.shape
    assert out.dtype == np.float32
    assert int(out[0, 0]) == 1
    assert int(out[0, 1]) == 0


def test_grayscale_input_preserved_and_processed():
    # Input is already single-channel uint8 HxW (MNIST-like)
    img = np.array([[0, 128], [200, 255]], dtype=np.uint8)
    # to_grayscale should accept this and return normalized float array (0..1) with same shape
    out = ImageQuantizer.to_grayscale(img, output_format="numpy")
    assert out.shape == img.shape
    # values normalized: 0->0.0, 128->~0.502, 200->~0.784, 255->1.0
    expected = np.array([[0.0, 128/255.0], [200/255.0, 1.0]], dtype=np.float32)
    np.testing.assert_allclose(out, expected, atol=1e-3)


def test_quantized_dataset_cache_and_shared_cache_behavior():
    # Create two images and labels
    imgs = [
        np.full((2, 2, 3), 0, dtype=np.uint8),     # all black
        np.full((2, 2, 3), 255, dtype=np.uint8),   # all white
    ]
    labels = [0, 1]
    base = FakeDataset(imgs, labels)

    # Wrapper with bit_depth_reduction op; cache local enabled
    ops = [("bit_depth_reduction", {"bits": 1})]
    qds = QuantizedDataset(base, ops=ops, cache=True, share_cache_with_base=False, output_format="numpy")
    item0_a = qds[0]  # (image, label)
    item0_b = qds[0]
    # Ensure label preserved
    assert item0_a[1] == labels[0]
    # Ensure the quantized image object is cached and returned by identity (same Python object)
    assert item0_a[0] is item0_b[0]

    # Now use shared cache with base; this should create _patchhub_quant_cache on underlying dataset
    qds_shared = QuantizedDataset(base, ops=ops, cache=True, share_cache_with_base=True, output_format="numpy")
    # Access item to populate shared cache
    _ = qds_shared[1]
    # underlying dataset should now have attribute _patchhub_quant_cache
    assert hasattr(base, "_patchhub_quant_cache")
    shared_cache = getattr(base, "_patchhub_quant_cache")
    # Cache key is tuple (ops_sig, base_idx); ensure a key for index 1 exists
    found = False
    for k in shared_cache.keys():
        if isinstance(k, tuple) and k[1] == 1:
            found = True
            break
    assert found, "esperava encontrar uma entrada no cache compartilhado para base index 1"


if __name__ == "__main__":
    pytest.main([__file__])