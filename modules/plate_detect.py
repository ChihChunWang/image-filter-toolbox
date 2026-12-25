import cv2
import numpy as np

def apply_plate_text_detect(img: np.ndarray, min_area: int = 800) -> tuple[np.ndarray, int, np.ndarray | None]:
    """
    使用 RETR_LIST 忽略車牌外框，直接找出所有獨立字元輪廓並合併成完整車牌區域。
    """
    result = img.copy()
    h_img, w_img = img.shape[:2]

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # 1. 反向二值化（黑字變白、白底變黑）
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # 2. 關鍵修正：改用 RETR_LIST（包含外框裡面的所有字元，不被車牌外框遮蔽）
    contours, _ = cv2.findContours(thresh, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    char_boxes = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        # 排除整張車牌的外框（寬度大於 80% 整張圖，或高度大於 80% 整張圖）
        if w > w_img * 0.80 or h > h_img * 0.80:
            continue
        # 排除太窄的雜訊線段；主車牌字元高度落在圖片高度的 20% ~ 75% 之間
        if h_img * 0.20 <= h <= h_img * 0.75 and w >= 5:
            char_boxes.append((x, y, w, h))

    if not char_boxes:
        return result, 0, None

    # 3. 合併所有字元的外框
    x1 = min(b[0] for b in char_boxes)
    y1 = min(b[1] for b in char_boxes)
    x2 = max(b[0] + b[2] for b in char_boxes)
    y2 = max(b[1] + b[3] for b in char_boxes)

    # 稍微留白，讓 Tesseract.js OCR 辨識邊緣字元（如 W、8）更準確
    pad_x = int((x2 - x1) * 0.03)
    pad_y = int((y2 - y1) * 0.08)
    x1 = max(0, x1 - pad_x)
    y1 = max(0, y1 - pad_y)
    x2 = min(w_img, x2 + pad_x)
    y2 = min(h_img, y2 + pad_y)

    roi = img[y1:y2, x1:x2].copy()
    cv2.rectangle(result, (x1, y1), (x2, y2), (0, 220, 0), 4)
    return result, 1, roi