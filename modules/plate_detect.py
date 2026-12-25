import cv2
import numpy as np

def apply_plate_text_detect(img: np.ndarray, min_area: int = 800) -> tuple[np.ndarray, int]:
    """
    先透過 Otsu / Sobel 取得文字二值圖，排除影像邊緣外框干擾後，
    使用適中核心橫向合併字元，精準框選車牌號碼與文字區塊。
    """
    result = img.copy()
    h_img, w_img = img.shape[:2]
    total_area = h_img * w_img

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)

    # 1. 使用反向二值化（直接抓深色字體，對清晰車牌號碼最有效）
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # 2. 清除最外圍邊界 3% 的框線（避免 7TYP290 跟車牌左右外框黏在一起）
    border_x = int(w_img * 0.03)
    border_y = int(h_img * 0.03)
    thresh[:, :border_x] = 0
    thresh[:, -border_x:] = 0
    thresh[:border_y, :] = 0
    thresh[-border_y:, :] = 0

    # 3. 適度的水平膨脹，把 7-T-Y-P-2-9-0 連成一排
    kw = max(5, int(w_img * 0.02))
    kh = max(3, int(h_img * 0.01))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh))
    dilated = cv2.dilate(thresh, kernel, iterations=1)

    # 4. 尋找輪廓
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    detected_count = 0

    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = w * h

        # 排除太小或整張圖的大框（放寬上限到 0.9）
        if area < int(min_area) or area > total_area * 0.9:
            continue

        aspect_ratio = w / float(h) if h > 0 else 0

        # 車牌號碼與橫向文字長寬比通常落在 1.8 ~ 8.0
        if 1.8 <= aspect_ratio <= 8.0:
            detected_count += 1
            cv2.rectangle(result, (x, y), (x + w, y + h), (0, 200, 255), 3)
            cv2.putText(
                result,
                f"Region #{detected_count}",
                (x, max(22, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 200, 255),
                2
            )

    return result, detected_count