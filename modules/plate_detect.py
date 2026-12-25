import cv2
import numpy as np

def apply_plate_text_detect(img: np.ndarray, min_area: int = 800) -> tuple[np.ndarray, int]:
    """
    透過邊緣偵測、輪廓篩選與幾何長寬比偵測車牌或橫向文字區域
    """
    result = img.copy()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # 雙邊濾波：保留邊緣同時降噪
    bfilter = cv2.bilateralFilter(gray, 11, 17, 17)
    edged = cv2.Canny(bfilter, 50, 200)

    # 水平膨脹，將相近的文字連成區塊
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 5))
    dilated = cv2.dilate(edged, kernel, iterations=1)

    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    detected_count = 0

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < int(min_area):
            continue

        x, y, w, h = cv2.boundingRect(cnt)
        aspect_ratio = w / float(h) if h > 0 else 0

        # 幾何條件：車牌／橫向文字區塊長寬比通常落在 1.8 ~ 6.5 之間
        if 1.8 <= aspect_ratio <= 6.5:
            detected_count += 1
            cv2.rectangle(result, (x, y), (x + w, y + h), (0, 200, 255), 3)
            cv2.putText(
                result,
                f"Region #{detected_count}",
                (x, max(20, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 200, 255),
                2
            )

    return result, detected_count