import numpy as np


def rgb_to_nchw(rgb: np.ndarray) -> np.ndarray:
    """Ảnh RGB uint8 đã resize/căn chỉnh; không tự đổi thứ tự kênh."""
    if rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
        raise ValueError('expected HWC RGB uint8')
    return np.ascontiguousarray((rgb.astype(np.float32) / 127.5 - 1).transpose(2, 0, 1)[None])


def l2_normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    norm = np.linalg.norm(x)
    if x.size != 128 or not np.isfinite(x).all() or not np.isfinite(norm) or norm <= 1e-12:
        raise ValueError('invalid embedding')
    return x / norm


def synthetic_inputs(size, count, seed):
    """Dữ liệu giả lập chỉ để đo graph, không dùng đánh giá độ chính xác."""
    rng = np.random.default_rng(seed)
    return [rgb_to_nchw(rng.integers(0, 256, (size, size, 3), dtype=np.uint8)) for _ in range(count)]
