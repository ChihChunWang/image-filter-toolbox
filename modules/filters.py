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


import math
from typing import Tuple, Optional, Dict, Any

def extract_metadata(filename: str, file_size_bytes: int, image_bgr: np.ndarray) -> Dict[str, Any]:
    """提取與計算影像基本中繼資訊"""
    h, w = image_bgr.shape[:2]
    c = image_bgr.shape[2] if len(image_bgr.shape) == 3 else 1
    file_size_kb = file_size_bytes / 1024.0
    return {
        "filename": filename or "Unknown",
        "resolution": f"{w} × {h}",
        "channels": c,
        "file_size_kb": f"{file_size_kb:.1f} KB" if file_size_bytes > 0 else "N/A",
        "aspect_ratio": f"{w / h:.2f}" if h > 0 else "N/A"
    }

def parse_and_validate_kernel(text_input: str, auto_normalize: bool) -> Tuple[Optional[np.ndarray], Optional[str]]:
    """解析與防呆校驗自訂二維卷積核陣列"""
    try:
        lines = [line.strip() for line in text_input.strip().split("\n") if line.strip()]
        if not lines:
            return None, "錯誤：卷積核不可以為空值。"

        matrix = [[float(val.strip()) for val in line.split(",") if val.strip() != ""] for line in lines]
        kernel = np.array(matrix, dtype=np.float32)

        if kernel.ndim != 2:
            return None, "錯誤：輸入必須為二維矩陣。"

        rows, cols = kernel.shape
        warning = None
        if rows != cols:
            warning = f"警告：{rows}×{cols} 非對稱矩陣，建議改為正方形。"
        elif rows % 2 == 0 or cols % 2 == 0:
            warning = f"注意：{rows}×{cols} 為偶數維度，通常建議使用奇數。"

        kernel_sum = np.sum(kernel)
        if kernel_sum == 0 and auto_normalize:
            return kernel, "提示：總和為 0，已自動關閉正規化以防止除以零。"

        if auto_normalize and kernel_sum != 0:
            kernel = kernel / kernel_sum

        return kernel, warning
    except ValueError:
        return None, "錯誤：矩陣包含無效字元，請以逗號 (,) 分隔、換行區分列。"
    except Exception as e:
        return None, f"未知錯誤: {str(e)}"

def apply_custom_filter(image_bgr: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """使用 OpenCV filter2D 執行自訂空間濾波"""
    return cv2.filter2D(image_bgr, -1, kernel)

def calculate_psnr(img_orig: np.ndarray, img_filtered: np.ndarray) -> Tuple[float, float]:
    """計算 PSNR 與 MSE"""
    mse = np.mean((img_orig.astype(np.float64) - img_filtered.astype(np.float64)) ** 2)
    if mse == 0:
        return float('inf'), 0.0
    psnr = 10.0 * math.log10((255.0 ** 2) / mse)
    return psnr, float(mse)

def get_color_space_channel(image_bgr: np.ndarray, mode: str) -> Tuple[np.ndarray, str]:
    """RGB / YUV 色彩空間轉換與單通道切換"""
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    if mode == "Original (RGB)":
        return image_bgr, "RGB 綜合強度"
    elif mode == "R 通道":
        return cv2.cvtColor(image_rgb[:, :, 0], cv2.COLOR_GRAY2BGR), "Red 通道"
    elif mode == "G 通道":
        return cv2.cvtColor(image_rgb[:, :, 1], cv2.COLOR_GRAY2BGR), "Green 通道"
    elif mode == "B 通道":
        return cv2.cvtColor(image_rgb[:, :, 2], cv2.COLOR_GRAY2BGR), "Blue 通道"

    image_yuv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2YUV)
    if mode == "YUV - Y 亮度":
        return cv2.cvtColor(image_yuv[:, :, 0], cv2.COLOR_GRAY2BGR), "Y (Luminance)"
    elif mode == "YUV - U 色度":
        return cv2.cvtColor(image_yuv[:, :, 1], cv2.COLOR_GRAY2BGR), "U (Chrominance)"
    elif mode == "YUV - V 色度":
        return cv2.cvtColor(image_yuv[:, :, 2], cv2.COLOR_GRAY2BGR), "V (Chrominance)"
    return image_bgr, "RGB 綜合強度"

def draw_histogram_image(display_bgr: np.ndarray, mode: str) -> np.ndarray:
    """使用 OpenCV 繪製 0-255 像素強度直方圖"""
    hist_w, hist_h = 512, 260
    canvas = np.full((hist_h + 40, hist_w + 40, 3), 255, dtype=np.uint8)

    if mode == "Original (RGB)":
        for i, col in enumerate([(255, 0, 0), (0, 180, 0), (0, 0, 255)]):
            hist = cv2.calcHist([display_bgr], [i], None, [256], [0, 256])
            cv2.normalize(hist, hist, 0, hist_h - 20, cv2.NORM_MINMAX)
            pts = np.array([[20 + x * 2, hist_h - int(hist[x])] for x in range(256)], np.int32)
            cv2.polylines(canvas, [pts], False, col, 2)
    else:
        gray = cv2.cvtColor(display_bgr, cv2.COLOR_BGR2GRAY)
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
        cv2.normalize(hist, hist, 0, hist_h - 20, cv2.NORM_MINMAX)
        color_map = {
            "R 通道": (60, 60, 230), "G 通道": (60, 180, 60), "B 通道": (230, 100, 60),
            "YUV - Y 亮度": (100, 100, 100), "YUV - U 色度": (200, 80, 180), "YUV - V 色度": (60, 150, 240)
        }
        bar_col = color_map.get(mode, (180, 100, 60))
        for x in range(256):
            cv2.line(canvas, (20 + x * 2, hist_h), (20 + x * 2, hist_h - int(hist[x])), bar_col, 2)

    cv2.line(canvas, (20, hist_h), (20 + hist_w, hist_h), (80, 80, 80), 2)
    cv2.putText(canvas, f"Histogram: {mode}", (20, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 40, 40), 1)
    cv2.putText(canvas, "0", (18, hist_h + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 80, 80), 1)
    cv2.putText(canvas, "128", (20 + 245, hist_h + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 80, 80), 1)
    cv2.putText(canvas, "255", (20 + 490, hist_h + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 80, 80), 1)
    return canvas