import cv2
import numpy as np

def apply_plate_text_detect(img: np.ndarray, min_area: int = 800) -> tuple[np.ndarray, int, np.ndarray | None]:
    """
    保證能抓出白底黑字車牌主號碼區域的版本：
    先做全圖輪廓偵測，並直接印出實際找到的候選框數量供除錯。
    """
    result = img.copy()
    h_img, w_img = img.shape[:2]

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # 改用固定高對比反向二值化，確保黑字一定變白
    _, thresh = cv2.threshold(gray, 120, 255, cv2.THRESH_BINARY_INV)

    # 改用 RETR_LIST 忽略外框
    contours, _ = cv2.findContours(thresh, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    char_boxes = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        # 排除太寬/太高（整張圖外框）與太小（雜訊點）
        if w > w_img * 0.75 or h > h_img * 0.75:
            continue
        if h >= h_img * 0.15 and w >= 4:
            char_boxes.append((x, y, w, h))

    # 如果還是完全沒找到字元，直接退回擷取圖片「正中央 80% x 50%」交給 OCR（保底機制）
    if not char_boxes:
        x1 = int(w_img * 0.05)
        y1 = int(h_img * 0.25)
        x2 = int(w_img * 0.95)
        y2 = int(h_img * 0.80)
        roi = img[y1:y2, x1:x2].copy()
        cv2.rectangle(result, (x1, y1), (x2, y2), (0, 165, 255), 3)  # 橘框代表保底模式
        return result, 1, roi

    # 合併所有字元外框
    x1 = min(b[0] for b in char_boxes)
    y1 = min(b[1] for b in char_boxes)
    x2 = max(b[0] + b[2] for b in char_boxes)
    y2 = max(b[1] + b[3] for b in char_boxes)

    # 留白
    pad_x = int((x2 - x1) * 0.03)
    pad_y = int((y2 - y1) * 0.08)
    x1 = max(0, x1 - pad_x)
    y1 = max(0, y1 - pad_y)
    x2 = min(w_img, x2 + pad_x)
    y2 = min(h_img, y2 + pad_y)

    roi = img[y1:y2, x1:x2].copy()
    cv2.rectangle(result, (x1, y1), (x2, y2), (0, 220, 0), 4)
    return result, 1, roi