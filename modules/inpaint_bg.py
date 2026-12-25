import cv2
import numpy as np

def apply_grabcut_bg_remove(img: np.ndarray, margin_percent: int = 10) -> np.ndarray:
    """使用 GrabCut 移除背景，保留畫面中央前景並將背景轉為白色"""
    h, w = img.shape[:2]
    # 縮小過大圖片以加快瀏覽器運算速度
    scale = 1.0
    if max(h, w) > 500:
        scale = 500.0 / max(h, w)
        work = cv2.resize(img, (int(w * scale), int(h * scale)))
    else:
        work = img.copy()

    wh, ww = work.shape[:2]
    mx = max(1, int(ww * (margin_percent / 100.0)))
    my = max(1, int(wh * (margin_percent / 100.0)))
    rect = (mx, my, ww - 2 * mx, wh - 2 * my)

    mask = np.zeros((wh, ww), np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)

    cv2.grabCut(work, mask, rect, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_RECT)
    mask2 = np.where((mask == 2) | (mask == 0), 0, 1).astype('uint8')

    # 背景換成純白色
    white_bg = np.full_like(work, 255)
    result = work * mask2[:, :, np.newaxis] + white_bg * (1 - mask2[:, :, np.newaxis])

    if scale != 1.0:
        result = cv2.resize(result, (w, h))
    return result

def apply_auto_inpainting(img: np.ndarray, thresh_val: int = 230) -> tuple[np.ndarray, int]:
    """自動偵測過亮瑕疵／反光點並使用 Telea Inpainting 演算法修復"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # 產生亮點遮罩
    _, mask = cv2.threshold(gray, int(thresh_val), 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.dilate(mask, kernel, iterations=1)

    damaged_pixels = int(cv2.countNonZero(mask))
    if damaged_pixels == 0:
        return img.copy(), 0

    result = cv2.inpaint(img, mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA)
    return result, damaged_pixels