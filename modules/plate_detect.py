import cv2
import numpy as np

def apply_plate_text_detect(img: np.ndarray, min_area: int = 800) -> tuple[np.ndarray, int, np.ndarray | None]:
    """
    精準偵測並只框選出「主車牌號碼」區域，排除州名與小字。
    回傳: (畫好框的圖片, 偵測數量, 裁切出的車牌號碼區域影像)
    """
    result = img.copy()
    h_img, w_img = img.shape[:2]
    total_area = h_img * w_img

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)

    # 1. 反向二值化（讓深色號碼變白色）
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # 2. 清除最外圍邊界 4%，避免黏到車牌邊框
    bx = int(w_img * 0.04)
    by = int(h_img * 0.04)
    thresh[:, :bx] = 0
    thresh[:, -bx:] = 0
    thresh[:by, :] = 0
    thresh[-by:, :] = 0

    # 3. 適度水平膨脹，將車牌號碼連成一整塊
    kw = max(5, int(w_img * 0.025))
    kh = max(3, int(h_img * 0.01))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh))
    dilated = cv2.dilate(thresh, kernel, iterations=1)

    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best_box = None
    best_score = 0

    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = w * h

        # 過濾太小或過大的區域
        if area < int(min_area) or area > total_area * 0.85:
            continue

        aspect_ratio = w / float(h) if h > 0 else 0
        # 計算垂直中心位置 (0.0 在最上面, 1.0 在最下面)
        cy_ratio = (y + h / 2.0) / float(h_img)

        # 車牌號碼條件：長寬比 1.8 ~ 8.0，且位於畫面中段 (20% ~ 82%)
        if 1.8 <= aspect_ratio <= 8.0 and 0.20 <= cy_ratio <= 0.82:
            # 用「面積 × 高度」當作分數，主車牌號碼一定是字最大最高的！
            score = area * h
            if score > best_score:
                best_score = score
                best_box = (x, y, w, h)

    if best_box is not None:
        x, y, w, h = best_box
        # 往外稍微留一點白邊，讓 OCR 辨識更準確
        pad_x = int(w * 0.03)
        pad_y = int(h * 0.08)
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(w_img, x + w + pad_x)
        y2 = min(h_img, y + h + pad_y)

        # 裁切出乾淨的車牌號碼區域供 OCR 讀取
        roi = img[y1:y2, x1:x2].copy()

        # 畫出綠框（代表唯一鎖定的主車牌號碼）
        cv2.rectangle(result, (x1, y1), (x2, y2), (0, 220, 0), 4)
        return result, 1, roi

    return result, 0, None