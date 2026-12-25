import cv2
import numpy as np

# 載入 OpenCV 內建的正面人臉分類器
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

def apply_face_mosaic(img: np.ndarray, mosaic_level: int = 15, only_box: bool = False) -> tuple[np.ndarray, int]:
    """
    偵測人臉並加上馬賽克或框選
    回傳: (處理後的影像, 偵測到的人臉數量)
    """
    result = img.copy()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 偵測人臉
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=8,
        minSize=(35, 35) 
    )
    
    block_size = max(2, int(mosaic_level))
    
    for (x, y, w, h) in faces:
        if only_box:
            # 僅畫出綠色框線
            cv2.rectangle(result, (x, y), (x + w, y + h), (0, 255, 0), 3)
        else:
            # 取出人臉區域 (ROI)
            roi = result[y:y+h, x:x+w]
            # 縮小再放大產生馬賽克效果
            small_w = max(1, w // block_size)
            small_h = max(1, h // block_size)
            small = cv2.resize(roi, (small_w, small_h), interpolation=cv2.INTER_LINEAR)
            mosaic = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
            result[y:y+h, x:x+w] = mosaic
            
    return result, len(faces)


def apply_face_sticker(img: np.ndarray, style_scale: float = 1.0) -> tuple[np.ndarray, int]:
    """在人臉眼部位置繪製造型墨鏡貼圖"""
    result = img.copy()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=8, minSize=(35, 35) )

    for (x, y, w, h) in faces:
        eye_y = int(y + h * 0.38)
        glass_w = int(w * 0.85 * style_scale)
        glass_h = int(h * 0.22 * style_scale)
        cx = x + w // 2
        x1 = max(0, cx - glass_w // 2)
        x2 = min(result.shape[1], cx + glass_w // 2)
        y1 = max(0, eye_y - glass_h // 2)
        y2 = min(result.shape[0], eye_y + glass_h // 2)

        # 左鏡片與右鏡片
        mid = cx
        cv2.rectangle(result, (x1, y1), (mid - 4, y2), (20, 20, 20), -1)
        cv2.rectangle(result, (mid + 4, y1), (x2, y2), (20, 20, 20), -1)
        # 鏡架連接橋
        cv2.line(result, (mid - 4, (y1 + y2) // 2), (mid + 4, (y1 + y2) // 2), (20, 20, 20), 4)
        # 反光亮線
        cv2.line(result, (x1 + 8, y1 + 6), (x1 + 22, y1 + 6), (200, 200, 200), 2)
        cv2.line(result, (mid + 12, y1 + 6), (mid + 26, y1 + 6), (200, 200, 200), 2)

    return result, len(faces)