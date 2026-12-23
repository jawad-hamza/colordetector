import ast
import sys
import cv2
import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from PySide6 import QtCore, QtWidgets, QtGui
from PySide6.QtGui import QImage, QMouseEvent, QColor
from PySide6.QtWidgets import QMessageBox, QInputDialog, QPushButton, QVBoxLayout, QLabel, QTableWidget, QTableWidgetItem

class ColorDatabase:
    def __init__(self, filename="colors.csv"):
        self.filename = filename
        self.model = None
        try:
            self.df = pd.read_csv(filename)
            self.train_model()
        except FileNotFoundError:
            self.df = pd.DataFrame(columns=["rgb", "number"])

    def save(self):
        self.df.to_csv(self.filename, index=False)

    def add_color(self, rgb, number):
        self.df = pd.concat([self.df, pd.DataFrame([{"rgb": str(tuple(int(c) for c in rgb)), "number": number}])], ignore_index=True)
        self.save()
        self.train_model()

    def train_model(self):
        if len(self.df) > 1:
            try:
                X = [ast.literal_eval(row["rgb"]) for _, row in self.df.iterrows() if pd.notnull(row["rgb"])]
                y = [row["number"] for _, row in self.df.iterrows() if pd.notnull(row["number"])]
                self.model = KNeighborsClassifier(n_neighbors=min(5, len(X)))
                self.model.fit(X, y)
            except:
                self.model = None

    def match_color(self, rgb):
        if self.model is not None:
            try:
                distances, indices = self.model.kneighbors([rgb])
                results = []
                for i, dist in zip(indices[0], distances[0]):
                    pred_rgb = ast.literal_eval(self.df.iloc[i]["rgb"])
                    pred_number = self.df.iloc[i]["number"]
                    confidence = max(0, int(100 - dist))
                    results.append((pred_number, pred_rgb, confidence))
                return results
            except:
                return []
        return []

class RecordVideo(QtCore.QObject):
    image_data = QtCore.Signal(np.ndarray)

    def __init__(self, camera_port=0, parent=None):
        super().__init__(parent)
        self.camera = cv2.VideoCapture(camera_port)
        self.timer = QtCore.QTimer()
        self.timer.timeout.connect(self.timerEvent)
        self.timer.start(100)

    def timerEvent(self):
        ret, frame = self.camera.read()
        if ret:
            self.image_data.emit(frame)

    def release_camera(self):
        self.timer.stop()
        self.camera.release()

class ColorPickerWidget(QtWidgets.QWidget):
    def __init__(self, mode="add", db=None):
        super().__init__()
        self.image = QImage()
        self.current_frame = None
        self.last_clicked_color = None
        self.mode = mode
        self.db = db
        self.detected_results = []
        self.last_rgb_used = None

        self.btn_layout = QtWidgets.QHBoxLayout()
        self.add_button = QPushButton("Add Mode")
        self.scan_button = QPushButton("Scan Mode")
        self.menu_button = QPushButton("Main Menu")

        self.add_button.clicked.connect(lambda: self.switch_mode("add"))
        self.scan_button.clicked.connect(lambda: self.switch_mode("scan"))
        self.menu_button.clicked.connect(self.show_main_menu)

        self.btn_layout.addWidget(self.add_button)
        self.btn_layout.addWidget(self.scan_button)
        self.btn_layout.addWidget(self.menu_button)

        self.main_layout = QtWidgets.QVBoxLayout(self)
        self.main_layout.addStretch()
        self.main_layout.addLayout(self.btn_layout)

    def switch_mode(self, new_mode):
        self.mode = new_mode

    def image_data_slot(self, image_data):
        self.current_frame = image_data.copy()
        h, w, _ = image_data.shape
        cx, cy = w // 2, h // 2
        region = image_data[cy - 3:cy + 4, cx - 3:cx + 4]
        avg_color = region.mean(axis=(0, 1)).astype(int)
        center_rgb = [avg_color[2], avg_color[1], avg_color[0]]
        self.last_rgb_used = center_rgb

        if self.mode == "scan":
            self.detected_results = self.db.match_color(center_rgb)

        self.image = self.get_qimage(image_data)
        self.update()

    def get_qimage(self, image: np.ndarray):
        height, width, channels = image.shape
        return QImage(image.data, width, height, 3 * width, QImage.Format_RGB888).rgbSwapped()

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)

        if not self.image.isNull():
            target_rect = QtCore.QRect(0, 0, self.width(), self.height())
            painter.drawImage(target_rect, self.image)

        if self.mode == "add" and self.last_clicked_color:
            text = f"R: {self.last_clicked_color[0]}, G: {self.last_clicked_color[1]}, B: {self.last_clicked_color[2]}"
            painter.setPen(QtGui.QColor("white"))
            painter.setFont(QtGui.QFont("Arial", 16))
            painter.drawText(10, 30, text)

        if self.mode == "scan":
            y = 30
            for i, result in enumerate(self.detected_results):
                msg = f"{i+1}) {result[0]} ({result[2]}%)"
                painter.setPen(QtGui.QColor("yellow"))
                painter.setFont(QtGui.QFont("Arial", 16))
                painter.drawText(10, y, msg)
                y += 25

        pen = QtGui.QPen(QtGui.QColor("red"), 2)
        painter.setPen(pen)
        center_x = self.width() // 2
        center_y = self.height() // 2
        painter.drawLine(center_x - 10, center_y, center_x + 10, center_y)
        painter.drawLine(center_x, center_y - 10, center_x, center_y + 10)

    def mousePressEvent(self, event: QMouseEvent):
        if self.mode == "add" and self.current_frame is not None:
            h, w, _ = self.current_frame.shape
            cx, cy = w // 2, h // 2
            region = self.current_frame[cy - 3:cy + 4, cx - 3:cx + 4]
            avg_color = region.mean(axis=(0, 1)).astype(int)
            rgb = (avg_color[2], avg_color[1], avg_color[0])
            self.last_clicked_color = rgb
            self.update()

            number, ok = QInputDialog.getText(self, "Color Number", "Enter number for this color:")
            if ok and number:
                self.db.add_color(rgb, number)

        elif self.mode == "scan" and self.last_rgb_used:
            confirm, ok = QInputDialog.getText(self, "Confirm Match", "Enter corrected number if wrong or skip:")
            if ok and confirm:
                self.db.add_color(self.last_rgb_used, confirm)

    def show_main_menu(self):
        window = self.window()
        self.parent().close()
        choose_mode()
        window.close()

class DatabaseViewer(QtWidgets.QWidget):
    def __init__(self, db):
        super().__init__()
        self.db = db
        layout = QVBoxLayout(self)
        self.table = QTableWidget()
        self.table.setColumnCount(3)
        self.table.setHorizontalHeaderLabels(["Serial", "Color", "RGB"])

        for i, row in self.db.df.iterrows():
            self.table.insertRow(i)
            self.table.setItem(i, 0, QTableWidgetItem(str(row["number"])))
            color = QColor(*ast.literal_eval(row["rgb"]))
            color_label = QLabel()
            color_label.setStyleSheet(f"background-color: {color.name()}; border: 1px solid black;")
            color_label.setFixedSize(40, 20)
            self.table.setCellWidget(i, 1, color_label)
            self.table.setItem(i, 2, QTableWidgetItem(str(row["rgb"])))

        layout.addWidget(self.table)
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.close)
        layout.addWidget(close_btn)

class MainWidget(QtWidgets.QWidget):
    def __init__(self, mode):
        super().__init__()
        self.db = ColorDatabase()
        self.color_picker = ColorPickerWidget(mode=mode, db=self.db)
        self.record_video = RecordVideo(0)
        self.record_video.image_data.connect(self.color_picker.image_data_slot)

        layout = QtWidgets.QVBoxLayout()
        layout.addWidget(self.color_picker)

        db_btn = QPushButton("Open Database")
        db_btn.clicked.connect(self.show_database)
        layout.addWidget(db_btn)

        self.setLayout(layout)

    def show_database(self):
        self.viewer = DatabaseViewer(self.db)
        self.viewer.show()

    def closeEvent(self, event):
        self.record_video.release_camera()
        event.accept()

def choose_mode():
    global main_window
    msg_box = QMessageBox()
    msg_box.setWindowTitle("Choose Mode")
    msg_box.setText("Which mode do you want to run?")
    add_btn = msg_box.addButton("Add Mode", QMessageBox.AcceptRole)
    scan_btn = msg_box.addButton("Scan Mode", QMessageBox.RejectRole)
    msg_box.exec()
    mode = "add" if msg_box.clickedButton() == add_btn else "scan"
    main_window = QtWidgets.QMainWindow()
    main_widget = MainWidget(mode)
    main_window.setCentralWidget(main_widget)
    main_window.setWindowTitle("Color Tool")
    main_window.resize(640, 480)
    QtWidgets.QApplication.instance().aboutToQuit.connect(main_widget.record_video.release_camera)
    main_window.show()

def main():
    app = QtWidgets.QApplication(sys.argv)
    choose_mode()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
