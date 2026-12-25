import cv2
import numpy as np
import base64
from js import document, window, Uint8Array, console
from pyodide.ffi import create_proxy
from modules import filters, face_detect, inpaint_bg, plate_detect


# 全域變數儲存目前原始圖片 (OpenCV BGR 格式)
current_original_img = None
current_processed_img = None

def show_error(msg: str):
    """顯示錯誤提示訊息"""
    alert_box = document.getElementById("error-alert")
    alert_box.innerText = f"⚠️ {msg}"
    alert_box.style.display = "block"
    document.getElementById("status-text").innerText = "操作發生錯誤"

def clear_error():
    """清除錯誤提示"""
    alert_box = document.getElementById("error-alert")
    alert_box.style.display = "none"

def cv2_to_base64(img: np.ndarray) -> str:
    """將 OpenCV 影像轉換為瀏覽器可顯示的 Base64 URL"""
    _, buffer = cv2.imencode('.png', img)
    b64_str = base64.b64encode(buffer).decode('utf-8')
    return f"data:image/png;base64,{b64_str}"

def update_param_ui(event=None):
    """根據選擇的功能動態顯示/隱藏參數滑桿"""
    func_type = document.getElementById("effect-select").value
    param_label = document.getElementById("param-label")
    param_slider = document.getElementById("param-slider")
    param_value = document.getElementById("param-value")
    param_group = document.getElementById("param-group")

    param_group.style.display = "flex"

    if func_type == "grayscale":
        param_group.style.display = "none"
    elif func_type == "blur":
        param_label.innerText = "模糊強度 (Kernel Size)"
        param_slider.min, param_slider.max, param_slider.step, param_slider.value = "1", "51", "2", "15"
    elif func_type == "sharpen":
        param_label.innerText = "銳化強度"
        param_slider.min, param_slider.max, param_slider.step, param_slider.value = "0.5", "5.0", "0.5", "1.5"
    elif func_type == "edge":
        param_label.innerText = "邊緣偵測閾值 (Threshold)"
        param_slider.min, param_slider.max, param_slider.step, param_slider.value = "10", "200", "10", "80"
    elif func_type == "threshold":
        param_label.innerText = "二值化門檻值"
        param_slider.min, param_slider.max, param_slider.step, param_slider.value = "0", "255", "5", "127"
    elif func_type == "brightness":
        param_label.innerText = "亮度調整"
        param_slider.min, param_slider.max, param_slider.step, param_slider.value = "-100", "100", "5", "30"
    elif func_type in ["face_mosaic", "face_box"]:
        if func_type == "face_box":
            param_group.style.display = "none"
        else:
            param_label.innerText = "馬賽克區塊大小"
            param_slider.min, param_slider.max, param_slider.step, param_slider.value = "5", "40", "1", "15"
    elif func_type == "face_sticker":
        param_label.innerText = "墨鏡貼圖縮放比例"
        param_slider.min, param_slider.max, param_slider.step, param_slider.value = "0.7", "1.4", "0.1", "1.0"
    elif func_type == "grabcut_bg":
        param_group.style.display = "none"
        param_slider.min, param_slider.max, param_slider.step, param_slider.value = "1", "25", "1", "2"
    elif func_type == "inpaint":
        param_label.innerText = "修復亮點閾值 (越大修復越少)"
        param_slider.min, param_slider.max, param_slider.step, param_slider.value = "180", "254", "2", "235"
    elif func_type == "plate_detect":
        param_label.innerText = "最小偵測區域面積"
        param_slider.min, param_slider.max, param_slider.step, param_slider.value = "300", "3000", "100", "800"

    document.getElementById("kernel-group").style.display = "flex" if func_type == "custom_kernel" else "none"
    document.getElementById("color-group").style.display = "flex" if func_type in ["color_channel", "color_hist"] else "none"
    if func_type in ["custom_kernel", "color_channel", "color_hist"]:
        param_group.style.display = "none"

    param_value.innerText = param_slider.value

async def on_slider_input(event):
    """滑桿移動時即時更新數值並重算結果"""
    document.getElementById("param-value").innerText = event.target.value
    if current_original_img is not None:
        await process_image()

async def handle_file_upload(event):
    """處理使用者上傳圖片，含格式錯誤檢查"""
    global current_original_img
    clear_error()
    files = event.target.files
    if files.length == 0:
        return
    
    file = files.item(0)
    # 錯誤處理：檢查檔案類型
    if not file.type.startswith("image/"):
        show_error("檔案格式錯誤！請上傳有效的圖片檔（JPG、PNG、WEBP 等）。")
        event.target.value = ""
        return

    try:
        array_buffer = await file.arrayBuffer()
        # 轉成 JavaScript 的 Uint8Array -> memoryview -> Python 的 bytes
        js_array = Uint8Array.new(array_buffer)
        byte_data = bytes(js_array.to_py())
        
        np_arr = np.frombuffer(byte_data, dtype=np.uint8)
        img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        
        if img is None:
            show_error("無法解析此圖片檔案，檔案可能已損毀。")
            return
            
        current_original_img = img
        meta = filters.extract_metadata(file.name, file.size, img)
        meta_bar = document.getElementById("metadata-bar")
        meta_bar.innerText = f"檔名：{meta['filename']} ｜ 解析度：{meta['resolution']} ｜ 比例：{meta['aspect_ratio']} ｜ 通道：{meta['channels']} ｜ 大小：{meta['file_size_kb']}"
        meta_bar.style.display = "block"
        document.getElementById("img-before").src = cv2_to_base64(current_original_img)
        document.getElementById("status-text").innerText = f"已載入圖片：{file.name} ({img.shape[1]}x{img.shape[0]})"
        await process_image()
    except Exception as e:
        show_error(f"讀取圖片時發生錯誤：{str(e)}")

async def load_sample_image(event=None):
    """產生內建範例圖 (幾何圖形 + 漸層 + 模擬臉部輪廓供測試)"""
    global current_original_img
    clear_error()
    
    # 建立一張 600x400 的彩色範例圖
    img = np.zeros((400, 600, 3), dtype=np.uint8)
    # 背景漸層
    for x in range(600):
        img[:, x] = [int(255 * x / 600), 120, int(255 * (1 - x / 600))]
    
    # 加入幾何形狀供濾鏡與邊緣偵測展示
    cv2.circle(img, (150, 200), 80, (0, 255, 255), -1)
    cv2.rectangle(img, (320, 100), (520, 300), (255, 255, 255), 5)
    cv2.putText(img, "OpenCV Demo", (180, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
    cv2.putText(img, "Sample Image", (335, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    current_original_img = img
    document.getElementById("img-before").src = cv2_to_base64(current_original_img)
    document.getElementById("status-text").innerText = "已載入內建範例圖片 (600x400)"
    await process_image()

async def capture_from_webcam(event=None):
    """從前端 <video> 擷取當前畫面"""
    global current_original_img
    clear_error()
    
    video = document.getElementById("webcam-video")
    if video.srcObject is None:
        show_error("請先點擊「開啟攝影機」按鈕！")
        return

    canvas = document.getElementById("hidden-canvas")
    canvas.width = video.videoWidth
    canvas.height = video.videoHeight
    ctx = canvas.getContext("2d")
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height)
    
    # 取得 base64 並解碼為 OpenCV 格式
    data_url = canvas.toDataURL("image/png")
    b64_data = data_url.split(",")[1]
    img_bytes = base64.b64decode(b64_data)
    np_arr = np.frombuffer(img_bytes, dtype=np.uint8)
    current_original_img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    
    document.getElementById("img-before").src = cv2_to_base64(current_original_img)
    document.getElementById("status-text").innerText = "已擷取攝影機畫面"
    await process_image()

async def process_image(event=None):
    """執行所選的影像處理功能"""
    global current_processed_img
    clear_error()

    # 錯誤處理：未上傳圖片就按執行
    if current_original_img is None:
        show_error("尚未載入任何圖片！請先「上傳圖片」、「使用範例圖」或「開啟攝影機拍照」。")
        return

    func_type = document.getElementById("effect-select").value
    param_val = float(document.getElementById("param-slider").value)
    
    try:
        if func_type == "grayscale":
            res = filters.apply_grayscale(current_original_img)
            msg = "已套用：灰階轉換"
        elif func_type == "blur":
            res = filters.apply_blur(current_original_img, int(param_val))
            msg = f"已套用：高斯模糊 (核心大小: {int(param_val)})"
        elif func_type == "sharpen":
            res = filters.apply_sharpen(current_original_img, param_val)
            msg = f"已套用：影像銳化 (強度: {param_val})"
        elif func_type == "edge":
            res = filters.apply_edge_detection(current_original_img, param_val, param_val * 2)
            msg = f"已套用：Canny 邊緣偵測 (閾值: {int(param_val)})"
        elif func_type == "threshold":
            res = filters.apply_threshold(current_original_img, int(param_val))
            msg = f"已套用：二值化 (門檻: {int(param_val)})"
        elif func_type == "brightness":
            res = filters.apply_brightness_contrast(current_original_img, brightness=int(param_val), contrast=1.0)
            msg = f"已套用：亮度調整 ({int(param_val)})"
        elif func_type == "face_mosaic":
            res, count = face_detect.apply_face_mosaic(current_original_img, int(param_val), only_box=False)
            msg = f"已套用：臉部偵測與馬賽克 (偵測到 {count} 張臉)"
        elif func_type == "face_box":
            res, count = face_detect.apply_face_mosaic(current_original_img, only_box=True)
            msg = f"已套用：臉部偵測框選 (偵測到 {count} 張臉)"
        elif func_type == "face_sticker":
            res, count = face_detect.apply_face_sticker(current_original_img, param_val)
            msg = f"已套用：臉部墨鏡貼圖 (偵測到 {count} 張臉)"
        elif func_type == "grabcut_bg":
            document.getElementById("status-text").innerText = "正在使用 AI 人像分割去背（首次執行需載入模型，約 2～3 秒）..."
            orig_b64 = cv2_to_base64(current_original_img)
            # 直接呼叫前端 MediaPipe AI 去背，取得透明背景 PNG 的 base64 URL
            b64_res = await window.removeBackgroundAI(orig_b64)
            
            document.getElementById("img-after").src = b64_res
            dl_btn = document.getElementById("download-btn")
            dl_btn.href = b64_res
            dl_btn.style.display = "inline-block"
            document.getElementById("status-text").innerText = "已套用：AI 人像分割去背（透明背景 PNG）"
            return  # 已經直接更新完畫面與下載連結，提早結束即可
        elif func_type == "inpaint":
            res, px = inpaint_bg.apply_auto_inpainting(current_original_img, int(param_val))
            msg = f"已套用：Inpainting 修復 (修復像素數: {px})"
        elif func_type == "plate_detect":
            res, count, roi = plate_detect.apply_plate_text_detect(current_original_img, int(param_val))
            if count > 0 and roi is not None:
                document.getElementById("status-text").innerText = "正在使用 OCR 辨識車牌號碼..."
                plate_text = await recognize_plate_text(roi)
                msg = f"偵測成功！車牌號碼：{plate_text}"
                # 也在圖片左上角直接印出讀到的號碼
                label_text = plate_text if plate_text.isascii() else "Unreadable"
                cv2.putText(res, f"Plate: {label_text}", (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 200, 0), 3)
            else:
                msg = "未偵測到明顯的車牌號碼區域，請嘗試調低最小面積滑桿。"
        elif func_type == "custom_kernel":
            raw_k = document.getElementById("kernel-input").value
            auto_norm = document.getElementById("kernel-normalize").checked
            kernel, warn = filters.parse_and_validate_kernel(raw_k, auto_norm)
            if kernel is None:
                show_error(warn)
                return
            res = filters.apply_custom_filter(current_original_img, kernel)
            psnr, mse = filters.calculate_psnr(current_original_img, res)
            psnr_str = "∞ (完全相同)" if psnr == float('inf') else f"{psnr:.2f} dB"
            msg = f"已套用：自訂卷積核 ｜ PSNR: {psnr_str} ｜ MSE: {mse:.2f}"
            if warn:
                msg += f" ({warn})"
        elif func_type == "color_channel":
            mode = document.getElementById("color-mode-select").value
            res, label = filters.get_color_space_channel(current_original_img, mode)
            msg = f"已套用：色彩空間轉換 ({label})"
        elif func_type == "color_hist":
            mode = document.getElementById("color-mode-select").value
            ch_img, label = filters.get_color_space_channel(current_original_img, mode)
            res = filters.draw_histogram_image(ch_img, mode)
            msg = f"已產生：{label} 強度直方圖"
        else:
            res = current_original_img
            msg = "未選擇功能"

        current_processed_img = res
        b64_res = cv2_to_base64(res)
        document.getElementById("img-after").src = b64_res
        
        # 設定下載連結
        dl_btn = document.getElementById("download-btn")
        dl_btn.href = b64_res
        dl_btn.style.display = "inline-block"
        
        document.getElementById("status-text").innerText = msg
    except Exception as e:
        show_error(f"影像處理過程發生錯誤：{str(e)}")

async def recognize_plate_text(roi_img: np.ndarray) -> str:
    """
    透過適度縮小尺寸、微調筆畫粗細與留白，避免 W 中間的白色縫隙黏住而被誤判成 N。
    """
    try:
        # 1. 轉為灰階
        gray = cv2.cvtColor(roi_img, cv2.COLOR_BGR2GRAY)

        # 2. 關鍵：將寬度等比例縮放到 320px 左右（平滑鋸齒，避免粗體字糊成一團）
        h, w = gray.shape[:2]
        if w > 320:
            scale = 320.0 / float(w)
            gray = cv2.resize(gray, (320, max(1, int(h * scale))), interpolation=cv2.INTER_AREA)

        # 3. 輕微擴張白色背景（等同於把黑色粗體字變細），拉開 W 中間的白色凹槽
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        thinned = cv2.dilate(gray, kernel, iterations=1)

        # 4. 四周補上足夠的純白邊框
        bordered = cv2.copyMakeBorder(thinned, 30, 30, 30, 30, cv2.BORDER_CONSTANT, value=255)
        data_url = cv2_to_base64(bordered)

        # 5. 設定單行模式 (PSM 7) + 車牌字元白名單
        options = window.Object.new()
        options.tessedit_char_whitelist = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-"
        options.tessedit_pageseg_mode = "7"

        res = await window.Tesseract.recognize(data_url, "eng", options)
        raw_text = res.data.text

        # 只保留大寫英文字母、數字與連字號
        cleaned = "".join(ch for ch in raw_text.upper() if ch.isalnum() or ch == "-")
        return cleaned if cleaned else "無法辨識"
    except Exception as e:
        console.error(f"OCR 錯誤: {e}")
        return "OCR 載入失敗"

def init():
    """初始化綁定事件"""
    document.getElementById("file-input").addEventListener("change", create_proxy(handle_file_upload))
    document.getElementById("effect-select").addEventListener("change", create_proxy(update_param_ui))
    document.getElementById("param-slider").addEventListener("input", create_proxy(on_slider_input))
    document.getElementById("btn-sample").addEventListener("click", create_proxy(load_sample_image))
    document.getElementById("btn-process").addEventListener("click", create_proxy(process_image))
    document.getElementById("btn-capture").addEventListener("click", create_proxy(capture_from_webcam))
    document.getElementById("color-mode-select").addEventListener("change", create_proxy(on_slider_input))

    update_param_ui()
    document.getElementById("loading-overlay").style.display = "none"
    document.getElementById("status-text").innerText = "Python 引擎準備就緒！請上傳圖片或點擊使用範例圖。"

init()