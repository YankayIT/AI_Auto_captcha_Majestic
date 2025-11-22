import sys
import time
import numpy as np
import pyautogui
import tensorflow as tf
from PyQt5 import QtCore, QtGui, QtWidgets
import pydirectinput
import keyboard
from dataclasses import dataclass

# === Конфигурация ===
@dataclass
class Config:
    MODEL_PATH: str = r"AI_captcha.tflite"
    REGION: tuple = (885, 905, 150, 150)
    IMG_SIZE: tuple = (128, 128)
    CLASSES: tuple = ('A', 'D', 'None', 'S', 'W')
    COOLDOWN: float = 0.25
    CONF_THRESHOLD: float = 0.9
    NONE_DELAY: float = 0.7
    HOTKEY: str = "f9"
    SHOW_PREVIEW: bool = False

cfg = Config()

interpreter = tf.lite.Interpreter(model_path=cfg.MODEL_PATH)
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()
print("Модель TFLite загружена")

def press_key(key: str):
    if key.upper() in {'W', 'A', 'S', 'D', 'E'}:
        pydirectinput.press(key.lower(), _pause=False)
        print(f"[+] Нажата клавиша: {key}")

def get_screenshot_grayscale() -> np.ndarray:
    return np.array(
        pyautogui.screenshot(region=cfg.REGION)
        .convert('L')
        .resize(cfg.IMG_SIZE)
    )

def predict_frame(frame: np.ndarray):
    img = (frame / 255.0).astype(np.float32)[None, ..., None]
    interpreter.set_tensor(input_details[0]['index'], img)
    interpreter.invoke()
    preds = interpreter.get_tensor(output_details[0]['index'])[0]
    idx = np.argmax(preds)
    return cfg.CLASSES[idx], preds[idx]

class Overlay(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowFlags(
            QtCore.Qt.FramelessWindowHint |
            QtCore.Qt.WindowStaysOnTopHint |
            QtCore.Qt.Tool
        )
        self.setAttribute(QtCore.Qt.WA_TranslucentBackground)
        self.setGeometry(*cfg.REGION)

        self.current_label = ""
        self.conf = 0.0
        self.last_pressed = None
        self.last_press_time = 0
        self.last_seen_action = time.time()
        self.e_pressed = False
        self.scanning_active = False

        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.loop)
        self.timer.start(50)

        keyboard.add_hotkey(cfg.HOTKEY, self.toggle_scan)
        print(f"🚀 Overlay запущен. Нажми {cfg.HOTKEY.upper()} для старта/остановки.")
        print(f"Если нет W/A/S/D более {cfg.NONE_DELAY} сек — нажимается E.")

    def toggle_scan(self):
        self.scanning_active = not self.scanning_active
        print("▶️ Сканирование ВКЛЮЧЕНО" if self.scanning_active else "⏸️ Сканирование ВЫКЛЮЧЕНО")
        if self.scanning_active:
            self.e_pressed = False
            press_key("E")

    def loop(self):
        frame = get_screenshot_grayscale()
        label, conf = predict_frame(frame)
        self.current_label, self.conf = label, conf

        if cfg.SHOW_PREVIEW:
            self.visualize(frame, label, conf)

        if not self.scanning_active:
            return

        now = time.time()
        if label != "None" and conf > cfg.CONF_THRESHOLD:
            if label != self.last_pressed or now - self.last_press_time > cfg.COOLDOWN:
                press_key(label)
                self.last_pressed, self.last_press_time = label, now
            self.last_seen_action, self.e_pressed = now, False
        elif now - self.last_seen_action > cfg.NONE_DELAY and not self.e_pressed:
            press_key("E")
            self.e_pressed, self.last_seen_action = True, now
            self.last_pressed = None

        self.update()

    def visualize(self, frame, label, conf):
        import cv2
        vis = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        cv2.putText(vis, f"{label} ({conf*100:.1f}%)", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("Recognition", vis)
        cv2.waitKey(1)

    def paintEvent(self, event):
        qp = QtGui.QPainter(self)
        qp.setRenderHint(QtGui.QPainter.Antialiasing)
        qp.setPen(QtGui.QPen(QtGui.QColor(255, 255, 0, 220), 3))
        qp.drawRect(0, 0, self.width() - 1, self.height() - 1)
        color = QtGui.QColor(0, 255, 0) if self.scanning_active else QtGui.QColor(255, 0, 0)
        qp.setPen(color)
        qp.setFont(QtGui.QFont("Arial", 16, QtGui.QFont.Bold))
        qp.drawText(10, self.height() - 10, f"{self.current_label} ({self.conf*100:.1f}%)")

def main():
    app = QtWidgets.QApplication(sys.argv)
    overlay = Overlay()
    overlay.show()
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()
