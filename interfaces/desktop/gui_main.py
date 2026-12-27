"""PyQt 桌面入口。模型和视频源由一个后台任务独占，界面只消费最新预览。"""
import sys
from collections import deque
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PyQt5 import QtCore, QtWidgets
from PyQt5.QtGui import QFontDatabase, QImage, QPixmap

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from core.config import Config
from core.inference import InferenceEngine
from interfaces.desktop.ui_layout import Ui_MainWindow
from interfaces.insights import CN, render


class DetectionWorker(QtCore.QThread):
    def __init__(self, engine, mode, source=None):
        super().__init__()
        self.engine = engine
        self.mode = mode
        self.source = source
        self.preview = deque(maxlen=1)
        self.message = ""

    def run(self):
        try:
            if self.mode == "load":
                self.engine = InferenceEngine()
                self.message = self.engine.status_message
            elif self.mode == "switch":
                self.engine.switch_model(self.source)
                self.message = "模型已切换"
            else:
                self.engine.reset()
                if self.mode == "image":
                    frame = cv2.imdecode(np.fromfile(self.source, dtype=np.uint8), cv2.IMREAD_COLOR)
                    if frame is None:
                        raise ValueError("无法读取图片")
                    self._publish(frame, self.engine.predict_image(frame), 0)
                    self.message = "静态辅助结果仅供参考"
                else:
                    self._stream()
        except Exception as exc:
            self.message = f"操作失败 · {exc}"

    def _stream(self):
        camera = self.mode == "camera"
        cap = cv2.VideoCapture(self.source)
        try:
            if not cap.isOpened():
                raise ValueError("无法打开摄像头" if camera else "无法打开视频")
            fps = cap.get(cv2.CAP_PROP_FPS)
            interval = 1 / fps if not camera and 1 <= fps <= 240 else 0
            buffers = self.engine.create_frame_buffers()
            count = 0
            while not self.isInterruptionRequested():
                start = perf_counter()
                ok, frame = cap.read()
                if not ok or frame is None:
                    if camera or not count:
                        raise ValueError("无法读取画面")
                    self.message = "视频已结束"
                    return
                if camera:
                    frame = cv2.flip(frame, 1)
                timestamp = start if camera or fps <= 0 else count / fps
                prediction = self.engine.predict_frame(frame, *buffers, timestamp=timestamp)
                self._publish(frame, prediction, len(buffers[0]))
                count += 1
                # 不跳过推理帧，处理速度超过原片帧率时限制播放速度。
                delay = interval - (perf_counter() - start)
                if delay > 0:
                    self.msleep(int(delay * 1000))
            self.message = "已停止"
        finally:
            cap.release()

    def _publish(self, frame, prediction, collected):
        label, probs, box = prediction
        if box is not None:
            x, y, w, h = box
            cv2.rectangle(frame, (x, y), (x + w, y + h), (160, 220, 32), 2)
        if label is not None:
            result = f"{CN.get(label, label)}  {max(probs):.1%}"
        elif box is None:
            result = "未检测到人脸"
        else:
            result = f"正在收集连续帧  {collected} / {self.engine.sequence_length}"
        if self.mode == "image":
            result = "静态辅助 · " + result
        panel, info = render(self.engine)
        self.preview.append((cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), result,
                             probs if label is not None else None, panel, info,
                             self.engine.stats.copy()))


def pixmap(rgb, size):
    height, width = rgb.shape[:2]
    image = QImage(rgb.data, width, height, rgb.strides[0], QImage.Format_RGB888)
    return QPixmap.fromImage(image).scaled(size, QtCore.Qt.KeepAspectRatio,
                                          QtCore.Qt.SmoothTransformation)


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.config = Config()
        font_path = self.config.get_font_path()
        if font_path and not QFontDatabase().families():
            QFontDatabase.addApplicationFont(font_path)
        self.ui = Ui_MainWindow()
        self.ui.setupUi(self)
        self.engine = None
        self.worker = None
        self.closing = False
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.update_frame)
        menu = self.menuBar().addMenu("模型")
        self.switch_action = menu.addAction("切换模型", self.switch_model)
        menu.addAction("查看可用模型", self.show_model_list)
        self.ui.pushButton_image.clicked.connect(self.run_image_predict)
        self.ui.pushButton_video.clicked.connect(self.run_video_predict)
        self.ui.pushButton_camera.clicked.connect(self.run_camera_predict)
        self.ui.pushButton_stop.clicked.connect(self.stop_detection)
        self.ui.set_labels([])
        self._start("load")

    def _start(self, mode, source=None):
        if self.worker is not None:
            return
        self.worker = DetectionWorker(self.engine, mode, source)
        self.worker.finished.connect(self._finished)
        self.switch_action.setEnabled(False)
        for button in self.ui.sources:
            button.setEnabled(False)
        self.ui.pushButton_stop.setEnabled(mode in ("camera", "video"))
        self.ui.visual.setText("等待人脸画面")
        self.ui.details.clear()
        self.ui.stats.clear()
        self.ui.result.setText("等待输入")
        self.update_prob_bars(None)
        if mode in ("load", "switch"):
            self.ui.display_frame.setText("正在加载模型…")
        else:
            self.ui.display_frame.setText("正在打开画面…")
            self.timer.start(33)
        source_name = {"load": "正在初始化", "switch": "正在切换模型", "camera": "摄像头"}
        self.statusBar().showMessage(source_name.get(mode) or Path(source).name)
        self.worker.start()

    def _finished(self):
        self.timer.stop()
        self.update_frame()
        job = self.worker
        self.engine = job.engine
        self.worker = None
        job.deleteLater()
        if self.closing:
            self.close()
            return
        self.statusBar().showMessage(job.message)
        self.statusBar().setToolTip(job.message)
        self.ui.pushButton_stop.setEnabled(False)
        self.switch_action.setEnabled(self.engine is not None)
        ready = self.engine is not None and self.engine.ready
        if ready:
            name = Path(self.engine.model_path).parent.name
            self.ui.model.setText(f"{self.engine.model_version.upper()}  ·  {name}  ·  "
                                  f"{len(self.engine.labels)} 类  ·  {self.engine.sequence_length} 帧")
            self.ui.model.setToolTip(str(self.engine.model_path))
            if self.ui.labels != list(self.engine.labels):
                self.ui.set_labels(self.engine.labels)
        else:
            self.ui.model.setText("模型未就绪")
            self.ui.set_labels([])
        detector_error = getattr(getattr(self.engine, "detector", None), "error", None)
        for button in self.ui.sources:
            button.setEnabled(ready and not detector_error)
        if job.mode in ("load", "switch"):
            if ready and not detector_error:
                self.ui.display_frame.setText("选择视频、摄像头或静态图片")
            else:
                self.ui.display_frame.setText("请检查模型及人脸关键点文件")
                self.ui.details.setText(self.engine.status_message if self.engine else job.message)
        elif job.message.startswith("操作失败"):
            self.ui.display_frame.setText("未能完成检测")

    def update_frame(self):
        if not self.worker or not self.worker.preview:
            return
        rgb, result, probs, panel, info, stats = self.worker.preview.popleft()
        self.ui.display_frame.setPixmap(pixmap(rgb, self.ui.display_frame.size()))
        self.ui.result.setText(result)
        self.update_prob_bars(probs)
        if panel is not None:
            self.ui.visual.setPixmap(pixmap(panel, self.ui.visual.size()))
        else:
            self.ui.visual.setText("等待人脸画面")
        self.ui.details.setText(info)
        if self.worker.mode != "image":
            self.ui.stats.setText(
                f"处理 {stats['frames']} 帧   ·   预测 {stats['predictions']} 次   ·   "
                f"耗时 {stats['latency_ms']:.1f} ms   ·   {stats['fps']:.1f} FPS"
            )

    def update_prob_bars(self, probs):
        for i, bar in enumerate(self.ui.progress_bars):
            bar.setValue(round(probs[i] * 1000) if probs is not None else 0)
            self.ui.percent_labels[i].setText(f"{probs[i]:.1%}" if probs is not None else "—")

    def show_model_list(self):
        paths = [path for _, path, _ in self.config.list_models()]
        QtWidgets.QMessageBox.information(self, "可用模型", "\n".join(paths) or "暂无已训练的模型")

    def switch_model(self):
        models = self.config.list_models()
        options = [f"{i}. {name}  ·  {acc}" for i, (name, _, acc) in enumerate(models, 1)]
        options.append("浏览本地权重文件…")
        choice, ok = QtWidgets.QInputDialog.getItem(self, "切换模型", "选择模型", options, 0, False)
        if not ok:
            return
        if choice == options[-1]:
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "选择模型", "", "权重 (*.pth *.pt)")
        else:
            path = models[options.index(choice)][1]
        if path:
            self._start("switch", path)

    def run_image_predict(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "选择图片", "", "图片 (*.png *.jpg *.jpeg *.bmp)")
        if path:
            self._start("image", path)

    def run_video_predict(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "选择视频", "", "视频 (*.mp4 *.avi *.mov *.mkv)")
        if path:
            self._start("video", path)

    def run_camera_predict(self):
        self._start("camera", 0)

    def stop_detection(self):
        if self.worker:
            self.worker.requestInterruption()
            self.ui.pushButton_stop.setEnabled(False)
            self.statusBar().showMessage("正在停止…")

    def closeEvent(self, event):
        if self.worker:
            self.closing = True
            self.stop_detection()
            event.ignore()
        else:
            event.accept()


def main():
    app = QtWidgets.QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
