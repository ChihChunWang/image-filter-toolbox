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
        minNeighbors=5,
        minSize=(30, 30)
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