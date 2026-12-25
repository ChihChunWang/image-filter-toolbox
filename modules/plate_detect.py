import cv2
import numpy as np

def apply_plate_text_detect(img: np.ndarray, min_area: int = 800) -> tuple[np.ndarray, int, np.ndarray | None]:
    """
    透過反向二值化 + 水平連通 + 同一水平線強制合併，完整框選所有車牌字元。
    """
    result = img.copy()
    h_img, w_img = img.shape[:2]

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # 1. 反向二值化（黑字變白、白底變黑）
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # 2. 只清除最外圍 1%（避免切掉貼邊的 W 或 8）
    bx = max(1, int(w_img * 0.01))
    by = max(1, int(h_img * 0.01))
    thresh[:, :bx] = 0
    thresh[:, -bx:] = 0
    thresh[:by, :] = 0
    thresh[-by:, :] = 0

    # 3. 尋找每一個「獨立字元」的輪廓（不做大幅膨脹，避免黏到外框）
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    char_boxes = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        # 排除整張車牌的外框（寬或高超過整張圖 85% 的就跳過）
        if w > w_img * 0.85 or h > h_img * 0.85:
            continue
        # 只要高度介於圖片高度的 20% ~ 75% 之間，就一定是主車牌字元（排除上方小標誌與下方小字）
        if h_img * 0.20 <= h <= h_img * 0.75 and w >= 5:
            char_boxes.append((x, y, w, h))

    if not char_boxes:
        return result, 0, None

    # 4. 直接取所有符合高度條件字元的「最大聯集外框」
    x1 = min(b[0] for b in char_boxes)
    y1 = min(b[1] for b in char_boxes)
    x2 = max(b[0] + b[2] for b in char_boxes)
    y2 = max(b[1] + b[3] for b in char_boxes)

    # 留一點白邊給 OCR
    pad_x = int((x2 - x1) * 0.03)
    pad_y = int((y2 - y1) * 0.08)
    x1 = max(0, x1 - pad_x)
    y1 = max(0, y1 - pad_y)
    x2 = min(w_img, x2 + pad_x)
    y2 = min(h_img, y2 + pad_y)

    roi = img[y1:y2, x1:x2].copy()
    cv2.rectangle(result, (x1, y1), (x2, y2), (0, 220, 0), 4)
    return result, 1, roi