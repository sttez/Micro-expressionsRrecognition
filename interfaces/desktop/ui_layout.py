"""桌面端布局。概率条按当前模型的类别顺序动态生成。"""
from PyQt5 import QtWidgets as W
from PyQt5.QtCore import Qt

from interfaces.insights import CN


class Ui_MainWindow:
    def setupUi(self, window):
        window.setWindowTitle("微表情识别系统")
        window.resize(1210, 750)
        central = W.QWidget()
        window.setCentralWidget(central)
        layout = W.QHBoxLayout(central)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(16)
        preview = W.QVBoxLayout()
        layout.addLayout(preview, 1)
        self.model = W.QLabel("正在加载模型…")
        self.model.setWordWrap(True)
        preview.addWidget(self.model)
        self.display_frame = W.QLabel("选择视频、摄像头或静态图片")
        self.display_frame.setMinimumSize(390, 300)
        self.display_frame.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Ignored)
        self.display_frame.setAlignment(Qt.AlignCenter)
        self.display_frame.setStyleSheet("background:#172634;color:#dbe7ee;border-radius:8px")
        preview.addWidget(self.display_frame, 1)
        self.stats = W.QLabel()
        preview.addWidget(self.stats)
        controls = W.QHBoxLayout()
        self.pushButton_video = W.QPushButton("打开视频")
        self.pushButton_camera = W.QPushButton("开启摄像头")
        self.pushButton_image = W.QPushButton("静态图片辅助")
        self.pushButton_stop = W.QPushButton("停止")
        self.sources = [self.pushButton_video, self.pushButton_camera, self.pushButton_image]
        for button in self.sources + [self.pushButton_stop]:
            controls.addWidget(button)
        preview.addLayout(controls)

        panel = W.QFrame()
        panel.setFixedWidth(512)
        panel.setObjectName("panel")
        layout.addWidget(panel)
        side = W.QVBoxLayout(panel)
        side.setContentsMargins(16, 14, 16, 14)
        side.setSpacing(9)
        side.addWidget(W.QLabel("分类概率"))
        self.result = W.QLabel("等待输入")
        self.result.setWordWrap(True)
        self.result.setStyleSheet("font-size:18px;font-weight:600;color:#135d64")
        side.addWidget(self.result)
        self.bars = W.QGridLayout()
        side.addLayout(self.bars, 1)
        side.addWidget(W.QLabel("面部特征与模型注意力"))
        self.visual = W.QLabel()
        self.visual.setAlignment(Qt.AlignCenter)
        self.visual.setFixedSize(480, 210)
        self.visual.setStyleSheet("background:#f0f4f6;color:#526777;border-radius:6px")
        side.addWidget(self.visual)
        self.details = W.QLabel()
        self.details.setWordWrap(True)
        side.addWidget(self.details)
        note = W.QLabel("静态图片仅供辅助参考。单帧无法反映微表情的动态变化。")
        note.setWordWrap(True)
        note.setStyleSheet("color:#536474;font-size:12px")
        side.addWidget(note)
        window.setStyleSheet("""
            QWidget { font-family:"Microsoft YaHei";font-size:14px;color:#1d3544 }
            QMainWindow { background:#edf2f5 }
            QFrame#panel { background:white;border-radius:8px }
            QPushButton { background:#135d64;color:white;padding:9px;border-radius:5px }
            QPushButton:hover { background:#21757d }
            QPushButton:disabled { background:#d5dfe5;color:#627681 }
            QProgressBar { border:none;background:#e9eff3;border-radius:4px }
            QProgressBar::chunk { background:#17837f;border-radius:4px }
        """)

    def set_labels(self, labels):
        while self.bars.count():
            widget = self.bars.takeAt(0).widget()
            widget.hide()
            widget.deleteLater()
        self.labels = list(labels)
        self.progress_bars = []
        self.percent_labels = []
        for row, name in enumerate(self.labels):
            caption = f"{CN[name]}  {name}" if name in CN else name
            self.bars.addWidget(W.QLabel(caption), row, 0)
            bar = W.QProgressBar()
            bar.setRange(0, 1000)
            bar.setTextVisible(False)
            bar.setFixedHeight(10)
            bar.setValue(0)
            self.bars.addWidget(bar, row, 1)
            self.progress_bars.append(bar)
            percent = W.QLabel("—")
            percent.setMinimumWidth(64)
            percent.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            self.bars.addWidget(percent, row, 2)
            self.percent_labels.append(percent)
        self.bars.setColumnStretch(1, 1)
