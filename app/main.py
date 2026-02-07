import os
import sys

# =========================================================================
# --- FIX LỖI DLL KHI ĐÓNG GÓI (PHẢI ĐẶT TRÊN CÙNG TRƯỚC KHI IMPORT TORCH) ---
# =========================================================================
if getattr(sys, 'frozen', False):
        # 1) Resolve base path
    if hasattr(sys, '_MEIPASS'):
        base_path = sys._MEIPASS
    else:
        base_path = os.path.dirname(sys.executable)

    # 2) Resolve torch/lib first
    torch_lib_path = os.path.join(base_path, "_internal", "torch", "lib")
    if not os.path.exists(torch_lib_path):
        torch_lib_path = os.path.join(base_path, "torch", "lib")

    # 3) Prefer torch/lib in DLL search path
    if os.path.exists(torch_lib_path):
        if hasattr(os, 'add_dll_directory'):
            os.add_dll_directory(torch_lib_path)
        os.environ['PATH'] = torch_lib_path + os.pathsep + os.environ.get('PATH', '')

        # Remove duplicate libiomp5md.dll in base_path if exists
        root_libiomp = os.path.join(base_path, "libiomp5md.dll")
        torch_libiomp = os.path.join(torch_lib_path, "libiomp5md.dll")
        if os.path.exists(root_libiomp) and os.path.exists(torch_libiomp):
            try:
                os.remove(root_libiomp)
            except Exception:
                pass

        # Preload torch's libiomp5md.dll
        try:
            import ctypes
            if os.path.exists(torch_libiomp):
                ctypes.CDLL(torch_libiomp)
        except Exception:
            pass

    # 4) Add base_path last (for Qt, etc.)
    if hasattr(os, 'add_dll_directory'):
        try:
            os.add_dll_directory(base_path)
        except Exception:
            pass

# QUAN TRỌNG: Import torch trước cv2 và numpy để tránh xung đột DLL (Lỗi 1114)
import torch
import torch.nn as nn
from torchvision import models, transforms
import cv2
import numpy as np
from PIL import Image

from PyQt6.QtWidgets import (QApplication, QMainWindow, QLabel, QPushButton, 
                             QVBoxLayout, QHBoxLayout, QWidget, QFileDialog, 
                             QMessageBox, QTabWidget, QFrame, QGraphicsDropShadowEffect,
                             QScrollArea)
from PyQt6.QtGui import QImage, QPixmap, QFont, QColor, QIcon, QPainter
from PyQt6.QtCore import QTimer, Qt, QUrl, QByteArray, QSize

from PyQt6.QtWebEngineWidgets import QWebEngineView
from PyQt6.QtSvgWidgets import QSvgWidget
from PyQt6.QtSvg import QSvgRenderer

# --- CẤU HÌNH ---
MODEL_PATH = "best_convnext_weighted_new.pth"
WEB_URL = "https://dermai-7xjv.onrender.com/"
LANGUAGES = {
    'VN': {
        'status_init': 'Chưa chọn vùng da để kiểm tra',
        'status_cam': 'Đang chạy Camera 300x300...',
        'status_analyzing': 'Đang phân tích AI...',
        'status_done': 'Phân tích hoàn tất!',
        'footer': 'Ảnh được xử lý Offline để đảm bảo quyền riêng tư.',
        'result_default': 'Kết quả phân tích sẽ hiển thị tại đây',
        'msg_no_cam': 'Không tìm thấy Camera PC!',
        'msg_no_model': 'Model AI chưa được tải thành công!',
        'disclaimer': '⚠️ <b>CẢNH BÁO:</b> Kết quả phân tích chỉ mang tính chất tham khảo. Không thay thế chẩn đoán y khoa. Hãy luôn tham khảo ý kiến bác sĩ chuyên khoa da liễu.'
    },
    'EN': {
        'status_init': 'No skin area selected',
        'status_cam': 'Running Camera 300x300...',
        'status_analyzing': 'AI Analyzing...',
        'status_done': 'Analysis completed!',
        'footer': 'Images processed Offline for privacy.',
        'result_default': 'Analysis results will appear here',
        'msg_no_cam': 'PC Camera not found!',
        'msg_no_model': 'AI Model not loaded!',
        'disclaimer': '⚠️ <b>WARNING:</b> Analysis results are for reference only. Does not replace medical diagnosis. Always consult a professional dermatologist.'
    }
}

CLASSES = [
    "Mụn trứng cá và da ửng đỏ", "Dày sừng quang hóa/Ác tính", "Viêm da cơ địa", "Viêm mô tế bào",
    "Chốc lở/Nhiễm khuẩn", "Khối u lành tính", "Bệnh da bọng nước", "Nhiễm trùng vi khuẩn khác",
    "Bệnh chàm", "Phát ban do thuốc", "Nhiễm nấm bàn chân", "Nấm móng", "Hắc lào",
    "Rụng tóc/Bệnh về tóc", "Da bình thường", "Herpes/HPV/STD", "Rối loạn sắc tố",
    "Lupus/Mô liên kết", "Khối u ác tính", "Ung thư hắc tố/Nốt ruồi", "Bệnh lý móng khác",
    "Ấu trùng di chuyển", "Viêm da tiếp xúc", "Vảy nến/Lichen", "Phát ban da",
    "Ghẻ/Lyme/Côn trùng", "Dày sừng tiết bã", "Bệnh toàn thân", "Nấm da/Candida",
    "Mề đay/Dị ứng", "U mạch máu", "Viêm mạch máu", "Thủy đậu", "Zona thần kinh", "Mụn cóc/Virus"
]

# --- BIỂU TƯỢNG SVG (BOOTSTRAP ICONS) ---
SVG_CAMERA = '''<svg xmlns="http://www.w3.org/2000/svg" width="32" height="32" fill="white" viewBox="0 0 16 16">
  <path d="M10.5 8.5a2.5 2.5 0 1 1-5 0 2.5 2.5 0 0 1 5 0z"/>
  <path d="M2 4a2 2 0 0 0-2 2v6a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V6a2 2 0 0 0-2-2h-1.172a2 2 0 0 1-1.414-.586l-.828-.828A2 2 0 0 0 9.172 2H6.828a2 2 0 0 0-1.414.586l-.828.828A2 2 0 0 1 3.172 4H2zm.5 2a.5.5 0 1 1 0-1 .5.5 0 0 1 0 1zm9 2.5a3.5 3.5 0 1 1-7 0 3.5 3.5 0 0 1 7 0z"/>
</svg>'''

SVG_RETRY = '''<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" fill="#555" viewBox="0 0 16 16">
  <path fill-rule="evenodd" d="M8 3a5 5 0 1 0 4.546 2.914.5.5 0 0 1 .908-.417A6 6 0 1 1 8 2v1z"/>
  <path d="M8 4.466V.534a.25.25 0 0 1 .41-.192l2.36 1.966c.12.1.12.284 0 .384L8.41 4.658A.25.25 0 0 1 8 4.466z"/>
</svg>'''

SVG_UPLOAD = '''<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" fill="#555" viewBox="0 0 16 16">
  <path d="M.5 9.9a.5.5 0 0 1 .5.5v2.5a1 1 0 0 0 1 1h12a1 1 0 0 0 1-1v-2.5a.5.5 0 0 1 1 0v2.5a2 2 0 0 1-2 2H2a2 2 0 0 1-2-2v-2.5a.5.5 0 0 1 .5-.5z"/>
  <path d="M7.646 1.146a.5.5 0 0 1 .708 0l3 3a.5.5 0 0 1-.708.708L8.5 2.707V11.5a.5.5 0 0 1-1 0V2.707L5.354 4.854a.5.5 0 1 1-.708-.708l3-3z"/>
</svg>'''


class WebTab(QWidget):
    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        self.browser = QWebEngineView()
        self.browser.setUrl(QUrl(WEB_URL))
        layout.addWidget(self.browser)

class AITab(QWidget):
    def __init__(self):
        super().__init__()
        self.current_frame = None
        self.timer = QTimer()
        self.cap = None
        self.current_lang = 'VN'
        self.is_camera_active = False
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self.load_model()
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        self.init_ui()

    def load_model(self):
        try:
            model = models.convnext_tiny(weights=None)
            in_f = model.classifier[2].in_features
            model.classifier[2] = nn.Sequential(
                nn.Linear(in_f, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(0.5),
                nn.Linear(512, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.4),
                nn.Linear(256, 35)
            )
            if os.path.exists(MODEL_PATH):
                check = torch.load(MODEL_PATH, map_location=self.device)
                # Tùy thuộc vào cách bạn lưu, có thể là check["model"] hoặc check trực tiếp
                state_dict = check["model"] if "model" in check else check
                model.load_state_dict(state_dict)
                return model.to(self.device).eval()
            return None
        except Exception as e:
            print(f"Lỗi load model: {e}")
            return None

    def svg_to_icon(self, svg_str, size=64):
        # Hàm hỗ trợ chuyển SVG string sang QIcon sắc nét
        svg_bytes = QByteArray(svg_str.encode('utf-8'))
        renderer = QSvgRenderer(svg_bytes)
        pixmap = QPixmap(size, size)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        renderer.render(painter)
        painter.end()
        return QIcon(pixmap)

    def init_ui(self):
        self.setStyleSheet("background-color: #f0f2f5;")
        main_layout = QVBoxLayout(self)
        
        # ĐỒNG BỘ TÊN BIẾN: self.phone_card
        self.phone_card = QFrame()
        self.phone_card.setFixedSize(380, 680)
        self.phone_card.setStyleSheet("background: white; border-radius: 30px; border: 1px solid #ddd;")
        
        shadow = QGraphicsDropShadowEffect()
        shadow.setBlurRadius(30); shadow.setColor(QColor(0, 0, 0, 50))
        self.phone_card.setGraphicsEffect(shadow)
        
        card_layout = QVBoxLayout(self.phone_card)
        card_layout.setContentsMargins(20, 15, 20, 15)

        # 1. Header
        header = QHBoxLayout()
        
        logo_container = QWidget()
        logo_layout = QHBoxLayout(logo_container)
        logo_layout.setContentsMargins(0, 0, 0, 0)
        logo_layout.setSpacing(8)
        
        logo_icon = QLabel()
        logo_icon.setPixmap(QPixmap("icon-main.png").scaled(22, 22, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
        
        logo_text = QLabel("<b>DermAI</b>")
        logo_text.setStyleSheet("font-size: 14px; color: #2c3e50; border: none;")
        
        logo_layout.addWidget(logo_icon)
        logo_layout.addWidget(logo_text)
        
        self.lang_btn = QPushButton("VN ▾")
        self.lang_btn.setFixedWidth(50)
        self.lang_btn.setStyleSheet("border: 1px solid #ddd; border-radius: 5px; background: #fff; font-size: 10px;")
        self.lang_btn.clicked.connect(self.toggle_language)
        header.addWidget(logo_container); header.addStretch(); header.addWidget(self.lang_btn)
        
        # 2. Status & Display
        self.status_label = QLabel(LANGUAGES['VN']['status_init'])
        self.status_label.setStyleSheet("color: #888; font-size: 11px; border: none;")
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.display_screen = QLabel()
        self.display_screen.setFixedSize(330, 240) 
        self.display_screen.setStyleSheet("background-color: #111; border-radius: 15px;")
        self.display_screen.setAlignment(Qt.AlignmentFlag.AlignCenter)

        # 3. Result Box (Top 5 Area) with Scroll
        self.result_scroll = QScrollArea()
        self.result_scroll.setFixedHeight(210)
        self.result_scroll.setWidgetResizable(True)
        self.result_scroll.setStyleSheet("border: none; background: transparent;")

        self.result_box = QLabel(LANGUAGES['VN']['result_default'])
        self.result_box.setWordWrap(True)
        self.result_box.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self.result_box.setStyleSheet("""
            QLabel {
                background: #f8f9fa;
                border: 1px solid #ececef;
                border-radius: 12px;
                padding: 10px;
                color: #2c3e50;
                font-size: 10px;
            }
        """)
        self.result_scroll.setWidget(self.result_box)

        # 4. Disclaimer
        self.disclaimer_label = QLabel(LANGUAGES['VN']['disclaimer'])
        self.disclaimer_label.setWordWrap(True)
        self.disclaimer_label.setAlignment(Qt.AlignmentFlag.AlignLeft)
        self.disclaimer_label.setStyleSheet("""
            background-color: #fff4e5;
            color: #663c00;
            border: 1px solid #ffe2b3;
            border-radius: 8px;
            padding: 8px;
            font-size: 9px;
        """)

        # 5. Buttons
        btns = QHBoxLayout()
        self.btn_retry = QPushButton()
        self.btn_shutter = QPushButton()
        self.btn_upload = QPushButton()
        
        # Thiết lập Icons từ SVG
        self.btn_retry.setIcon(self.svg_to_icon(SVG_RETRY))
        self.btn_retry.setIconSize(QSize(20, 20))
        
        self.btn_shutter.setIcon(self.svg_to_icon(SVG_CAMERA))
        self.btn_shutter.setIconSize(QSize(32, 32))
        
        self.btn_upload.setIcon(self.svg_to_icon(SVG_UPLOAD))
        self.btn_upload.setIconSize(QSize(20, 20))

        btn_style = "QPushButton { border-radius: 20px; background: #f0f0f0; border: 1px solid #ddd; }"
        self.btn_retry.setFixedSize(40, 40); self.btn_retry.setStyleSheet(btn_style)
        self.btn_upload.setFixedSize(40, 40); self.btn_upload.setStyleSheet(btn_style)
        self.btn_shutter.setFixedSize(60, 60); self.btn_shutter.setStyleSheet("QPushButton { border-radius: 30px; background: #2196F3; border: none; }")
        
        btns.addStretch(); btns.addWidget(self.btn_retry); btns.addSpacing(15); btns.addWidget(self.btn_shutter); btns.addSpacing(15); btns.addWidget(self.btn_upload); btns.addStretch()

        self.footer_label = QLabel(LANGUAGES['VN']['footer'])
        self.footer_label.setStyleSheet("font-size: 9px; color: #aaa; border: none;")
        self.footer_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        card_layout.addLayout(header)
        card_layout.addWidget(self.status_label)
        card_layout.addWidget(self.display_screen, alignment=Qt.AlignmentFlag.AlignCenter)
        card_layout.addWidget(self.result_scroll)
        card_layout.addWidget(self.disclaimer_label)
        card_layout.addLayout(btns)
        card_layout.addWidget(self.footer_label)

        main_layout.addWidget(self.phone_card, alignment=Qt.AlignmentFlag.AlignCenter)

        self.btn_upload.clicked.connect(self.handle_upload)
        self.btn_shutter.clicked.connect(self.handle_camera)
        self.btn_retry.clicked.connect(self.reset_app)

    def toggle_language(self):
        self.current_lang = 'EN' if self.current_lang == 'VN' else 'VN'
        data = LANGUAGES[self.current_lang]
        self.lang_btn.setText(f"{self.current_lang} ▾")
        self.status_label.setText(data['status_init'])
        self.result_box.setText(data['result_default'])
        self.disclaimer_label.setText(data['disclaimer'])
        self.footer_label.setText(data['footer'])

    def handle_upload(self):
        path, _ = QFileDialog.getOpenFileName(self, "Chọn ảnh", "", "Images (*.png *.jpg *.jpeg)")
        if path:
            self.stop_camera()
            self.current_frame = np.array(Image.open(path).convert('RGB'))
            pix = QPixmap(path).scaled(330, 330, Qt.AspectRatioMode.KeepAspectRatioByExpanding, Qt.TransformationMode.SmoothTransformation)
            self.display_screen.setPixmap(pix)
            self.status_label.setText(f"Đã tải: {os.path.basename(path)}")

    def handle_camera(self):
        if self.current_frame is not None and not self.is_camera_active:
            self.run_ai_prediction()
            return
        if self.is_camera_active:
            ret, frame = self.cap.read()
            if ret:
                self.current_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                self.stop_camera(); self.run_ai_prediction()
            return
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            QMessageBox.critical(self, "Lỗi", LANGUAGES[self.current_lang]['msg_no_cam']); return
        self.timer.timeout.connect(self.update_frame)
        self.timer.start(30); self.is_camera_active = True
        self.status_label.setText(LANGUAGES[self.current_lang]['status_cam'])

    def update_frame(self):
        ret, frame = self.cap.read()
        if ret:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w, _ = frame.shape
            side = min(h, w)
            crop = frame[(h-side)//2:(h+side)//2, (w-side)//2:(w+side)//2]
            q_img = QImage(crop.data, side, side, side*3, QImage.Format.Format_RGB888)
            self.display_screen.setPixmap(QPixmap.fromImage(q_img).scaled(330, 330))

    def stop_camera(self):
        self.timer.stop()
        if self.cap: self.cap.release()
        self.is_camera_active = False

    def reset_app(self):
        self.stop_camera(); self.display_screen.clear(); self.current_frame = None
        self.result_box.setText(LANGUAGES[self.current_lang]['result_default'])
        self.status_label.setText(LANGUAGES[self.current_lang]['status_init'])

    def run_ai_prediction(self):
        if self.model is None:
            QMessageBox.warning(self, "Lỗi", LANGUAGES[self.current_lang]['msg_no_model']); return
        try:
            self.status_label.setText(LANGUAGES[self.current_lang]['status_analyzing'])
            pil_img = Image.fromarray(self.current_frame)
            input_tensor = self.transform(pil_img).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                out = self.model(input_tensor)
                prob = torch.nn.functional.softmax(out[0], dim=0)
                top5_p, top5_i = torch.topk(prob, 5)

            res_html = "<b>KẾT QUẢ CHẨN ĐOÁN (TOP 5):</b><br>"
            for i in range(5):
                name = CLASSES[top5_i[i].item()]
                conf = top5_p[i].item() * 100
                res_html += f"<br><b>{i+1}. {name}</b><br>"
                res_html += f"Xác suất: {conf:.1f}%"
                if i < 4: res_html += "<br>"+"-"*45
            
            self.result_box.setText(res_html)
            self.status_label.setText(LANGUAGES[self.current_lang]['status_done'])
        except Exception as e:
            QMessageBox.critical(self, "Lỗi AI", str(e))

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("DermAI System (PC)")
        self.setWindowIcon(QIcon("icon-main.png"))
        self.setGeometry(100, 100, 1100, 800)
        self.tabs = QTabWidget()
        self.setCentralWidget(self.tabs)
        self.tabs.addTab(WebTab(), "🌍 Hệ thống Online")
        self.tabs.addTab(AITab(), "🔬 Chẩn đoán AI (Offline)")

if __name__ == "__main__":
    app = QApplication(sys.argv)
    
    # Fix để hiện icon ở Taskbar Windows
    try:
        import ctypes
        myappid = 'dermai.system.pc.1.0'
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(myappid)
    except Exception:
        pass

    app.setWindowIcon(QIcon("icon-main.png"))
    window = MainWindow()
    window.show()
    sys.exit(app.exec())