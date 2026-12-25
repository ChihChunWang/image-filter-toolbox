import cv2
import numpy as np

def apply_plate_text_detect(img: np.ndarray, min_area: int = 800) -> tuple[np.ndarray, int]:
    """
    透過垂直邊緣偵測 (Sobel) + 形態學閉運算 + 幾何長寬比，精準框選車牌號碼與橫向文字區域
    """
    result = img.copy()
    h_img, w_img = img.shape[:2]
    total_area = h_img * w_img

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # 高斯模糊降噪，保留文字輪廓
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # 1. 使用 Sobel 偵測垂直邊緣（車牌與文字有大量密集的垂直筆畫）
    sobel_x = cv2.Sobel(blur, cv2.CV_8U, 1, 0, ksize=3)
    _, thresh = cv2.threshold(sobel_x, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # 2. 形態學閉運算：把同一行的字元橫向連成一個區塊，但不跟上下外框黏在一起
    # 根據圖片寬度動態決定核心大小，避免大圖連不起來、小圖黏成一團
    kw = max(9, int(w_img * 0.03))
    kh = max(3, int(h_img * 0.015))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    # 3. 輕微侵蝕再膨脹，去掉雜訊點
    closed = cv2.erode(closed, None, iterations=1)
    closed = cv2.dilate(closed, None, iterations=1)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    detected_count = 0

    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = w * h

        # 過濾條件 1：面積必須大於滑桿設定，且不能大到幾乎等於整張圖
        if area < int(min_area) or area > total_area * 0.8:
            continue

        aspect_ratio = w / float(h) if h > 0 else 0

        # 過濾條件 2：橫向文字／車牌號碼長寬比通常落在 1.8 ~ 7.5 之間
        if 1.8 <= aspect_ratio <= 7.5:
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