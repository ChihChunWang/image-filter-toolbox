import cv2
import numpy as np

def apply_grayscale(img: np.ndarray) -> np.ndarray:
    """灰階轉換"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

def apply_blur(img: np.ndarray, ksize: int = 15) -> np.ndarray:
    """高斯模糊 (確保 kernel size 為奇數)"""
    k = int(ksize)
    if k % 2 == 0:
        k += 1
    k = max(1, k)
    return cv2.GaussianBlur(img, (k, k), 0)

def apply_sharpen(img: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """影像銳化"""
    kernel = np.array([
        [0, -1, 0],
        [-1, 5 + strength, -1],
        [0, -1, 0]
    ], dtype=np.float32)
    # 正規化避免過曝
    kernel = kernel / (1 + strength) if strength > 0 else kernel
    # 改用標準 Unsharp Masking 效果更平滑可控
    blurred = cv2.GaussianBlur(img, (5, 5), 0)
    return cv2.addWeighted(img, 1.0 + strength, blurred, -strength, 0)

def apply_edge_detection(img: np.ndarray, low_thresh: int = 50, high_thresh: int = 150) -> np.ndarray:
    """Canny 邊緣偵測"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, int(low_thresh), int(high_thresh))
    return cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

def apply_threshold(img: np.ndarray, thresh_val: int = 127) -> np.ndarray:
    """二值化處理"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, int(thresh_val), 255, cv2.THRESH_BINARY)
    return cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR)

def apply_brightness_contrast(img: np.ndarray, brightness: int = 0, contrast: float = 1.0) -> np.ndarray:
    """亮度與對比度調整"""
    return cv2.convertScaleAbs(img, alpha=float(contrast), beta=int(brightness))