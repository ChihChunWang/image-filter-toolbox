import cv2
import numpy as np

def apply_plate_text_detect(img: np.ndarray, min_area: int = 800) -> tuple[np.ndarray, int, np.ndarray | None]:
    """
    同時相容「純車牌特寫圖」與「實車照片」的偵測邏輯：
    先篩選出符合單一英數字元比例的輪廓，再合併同一水平線上最整齊的一排字元。
    """
    result = img.copy()
    h_img, w_img = img.shape[:2]

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # 使用自適應二值化，對有陰影或反光的實車照片效果比固定閾值好很多
    thresh = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 10
    )

    contours, _ = cv2.findContours(thresh, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    char_boxes = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = w * h
        if area < max(150, int(min_area * 0.15)):
            continue
        if w > w_img * 0.5 or h > h_img * 0.7:
            continue

        # 單一車牌字元特徵：通常是直立的（高度大於寬度，長寬比 w/h 介於 0.18 ~ 1.1）
        # 這一步會直接把保險桿的「橫向黑色格柵」全部過濾掉！
        aspect = w / float(h) if h > 0 else 0
        if 0.18 <= aspect <= 1.1 and h >= h_img * 0.08:
            char_boxes.append((x, y, w, h))

    if not char_boxes:
        return result, 0, None

    # 依照「垂直中心點」與「高度」尋找同一排最多字元的群組（車牌號碼）
    best_group = []
    for anchor in char_boxes:
        ax, ay, aw, ah = anchor
        acy = ay + ah / 2.0
        group = []
        for box in char_boxes:
            bx, by, bw, bh = box
            bcy = by + bh / 2.0
            # 同一排條件：垂直中心差距小於高度一半，且字元高度相近 (0.6 ~ 1.5 倍)
            if abs(bcy - acy) <= ah * 0.5 and 0.6 * ah <= bh <= 1.5 * ah:
                group.append(box)
        if len(group) > len(best_group):
            best_group = group

    if not best_group:
        return result, 0, None

    # 合併該群組的外框
    x1 = min(b[0] for b in best_group)
    y1 = min(b[1] for b in best_group)
    x2 = max(b[0] + b[2] for b in best_group)
    y2 = max(b[1] + b[3] for b in best_group)

    # 留一點白邊給 OCR
    pad_x = int((x2 - x1) * 0.04)
    pad_y = int((y2 - y1) * 0.10)
    x1 = max(0, x1 - pad_x)
    y1 = max(0, y1 - pad_y)
    x2 = min(w_img, x2 + pad_x)
    y2 = min(h_img, y2 + pad_y)

    roi = img[y1:y2, x1:x2].copy()
    cv2.rectangle(result, (x1, y1), (x2, y2), (0, 220, 0), 4)
    return result, 1, roi