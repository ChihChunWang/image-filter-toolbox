import cv2
import numpy as np

def apply_plate_text_detect(img: np.ndarray, min_area: int = 800) -> tuple[np.ndarray, int, np.ndarray | None]:
    """
    精準偵測並合併同一行的「主車牌號碼」字元，避免因間距較寬只框到一半。
    回傳: (畫好框的圖片, 偵測數量, 裁切出的車牌號碼區域影像)
    """
    result = img.copy()
    h_img, w_img = img.shape[:2]

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)

    # 1. 反向二值化（讓深色號碼變白色）
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # 2. 清除最外圍邊界 4%，避免黏到車牌外框
    bx = int(w_img * 0.04)
    by = int(h_img * 0.04)
    thresh[:, :bx] = 0
    thresh[:, -bx:] = 0
    thresh[:by, :] = 0
    thresh[-by:, :] = 0

    # 3. 較寬的水平膨脹，把字元與連字號 (-) 橫向連成一整塊
    kw = max(9, int(w_img * 0.05))
    kh = max(3, int(h_img * 0.01))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh))
    dilated = cv2.dilate(thresh, kernel, iterations=1)

    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # 收集所有位於中段、符合高度條件的候選框
    candidates = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = w * h
        cy_ratio = (y + h / 2.0) / float(h_img)

        # 過濾掉太小的雜訊，並只保留位於畫面中段 (20% ~ 85%) 且有一定高度的字元區塊
        if area >= max(200, int(min_area * 0.3)) and 0.20 <= cy_ratio <= 0.85 and h > h_img * 0.12:
            candidates.append((x, y, w, h))

    if not candidates:
        return result, 0, None

    # 4. 找出最高的區塊作為主號碼的基準行，並合併所有與它「位於同一水平線」的區塊
    anchor = max(candidates, key=lambda b: b[2] * b[3])
    ax, ay, aw, ah = anchor
    anchor_cy = ay + ah / 2.0

    same_row = []
    for (x, y, w, h) in candidates:
        cy = y + h / 2.0
        # 如果垂直中心差距在主區塊高度的 0.5 倍以內，就視為同一排的車牌號碼
        if abs(cy - anchor_cy) <= ah * 0.5:
            same_row.append((x, y, w, h))

    # 計算合併後的完整外框
    x1 = min(b[0] for b in same_row)
    y1 = min(b[1] for b in same_row)
    x2 = max(b[0] + b[2] for b in same_row)
    y2 = max(b[1] + b[3] for b in same_row)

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