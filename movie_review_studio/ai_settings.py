"""Local Ollama model selection and connection checks."""
from PySide6.QtCore import QSettings, QThreadPool, QTimer
from PySide6.QtWidgets import (
    QComboBox, QDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit, QPlainTextEdit, QPushButton,
)

from . import ai_diagnostic, local_ai


def settings():
    return QSettings("MovieReviewStudio", "LocalAI")


def model_choices(installed, vision, text):
    visual = [name for name in installed if "moondream" in name.casefold()]
    planners = [name for name in installed if "moondream" not in name.casefold()]
    return (visual or [vision or local_ai.DEFAULT_MODEL], planners or [text or "qwen2.5:3b"])


class AISettingsDialog(QDialog):
    def __init__(self, parent, job_type):
        super().__init__(parent)
        self.job_type = job_type
        self.job = None
        self.setWindowTitle("AI Settings")
        self.resize(640, 435)
        layout = QFormLayout(self)
        self.connection = QLabel("Detecting the local Ollama service…")
        layout.addRow("Ollama server", self.connection)
        self.address = QLineEdit(local_ai.endpoint())
        layout.addRow("Server address", self.address)
        self.vision_status, self.text_status, self.speech_status = QLabel(), QLabel(), QLabel()
        layout.addRow("Moondream availability", self.vision_status)
        layout.addRow("Qwen availability", self.text_status)
        layout.addRow("Speech transcription", self.speech_status)
        self.hardware = QLabel("Detecting hardware…")
        self.hardware.setWordWrap(True)
        layout.addRow("Hardware", self.hardware)
        self.vision = QComboBox()
        self.text = QComboBox()
        saved = settings()
        self.vision.addItem(saved.value("vision", local_ai.DEFAULT_MODEL, str))
        self.text.addItem(saved.value("text", "qwen2.5:3b", str))
        layout.addRow("Vision model", self.vision)
        layout.addRow("Text model", self.text)
        self.vision.currentTextChanged.connect(lambda name: self.store("vision", name))
        self.text.currentTextChanged.connect(lambda name: self.store("text", name))
        self.reconnect = QPushButton("Reconnect")
        self.start = QPushButton("Start Ollama")
        self.start.setEnabled(False)
        self.start.clicked.connect(self.start_ollama)
        self.reconnect.clicked.connect(self.reconnect_ollama)
        services = QHBoxLayout()
        services.addWidget(self.reconnect)
        services.addWidget(self.start)
        layout.addRow(services)
        self.buttons = [self.reconnect, self.start]
        row = QHBoxLayout()
        for title, kind in (("Test Vision AI", "vision"), ("Test Text AI", "text"),
                            ("Test All Connections", "all")):
            button = QPushButton(title)
            button.clicked.connect(lambda _checked=False, selected=kind: self.test(selected))
            self.buttons.append(button)
            row.addWidget(button)
        layout.addRow(row)
        self.results = QPlainTextEdit()
        self.results.setReadOnly(True)
        self.results.setPlaceholderText("Connection test results appear here.")
        layout.addRow(self.results)
        done = QPushButton("Done")
        done.clicked.connect(self.accept)
        layout.addRow(done)
        self.timer = QTimer(self)
        self.timer.setInterval(12000)
        self.timer.timeout.connect(self.detect)
        self.timer.start()
        self.hardware.setText(ai_diagnostic.hardware_summary())
        QTimer.singleShot(0, self.detect)

    @staticmethod
    def store(key, value):
        if value:
            saved = settings()
            saved.setValue(key, value)
            saved.sync()

    def reject(self):
        if self.job is None:
            super().reject()

    def accept(self):
        if self.job is None:
            super().accept()

    def execute(self, operation, done, failed=None):
        if self.job:
            return
        for button in self.buttons:
            button.setEnabled(False)
        self.job = self.job_type(operation)

        def complete(value, callback):
            self.job = None
            for button in self.buttons:
                button.setEnabled(True)
            callback(value)

        self.job.signals.result.connect(lambda value: complete(value, done))
        self.job.signals.error.connect(lambda error: complete(error, failed or self.results.setPlainText))
        QThreadPool.globalInstance().start(self.job)

    def reconnect_ollama(self):
        try:
            self.store("ollama_endpoint", local_ai.validate_endpoint(self.address.text()))
        except ValueError as error:
            self.results.setPlainText(str(error))
            return
        self.detect()

    def start_ollama(self):
        self.execute(lambda _: local_ai.start_server(), lambda _: self.detect(), self.results.setPlainText)

    def detect(self):
        vision, text = self.vision.currentText(), self.text.currentText()

        def work(_progress):
            try:
                return local_ai.discover(), "", False
            except RuntimeError as error:
                return None, str(error), isinstance(error, local_ai.OllamaRefused)

        def done(result):
            status, error, refused = result
            installed_exe = bool(local_ai.executable())
            self.start.setEnabled(refused and installed_exe)
            self.speech_status.setText("Local faster-whisper configured" if local_ai.whisper_python()
                                       else "Timed SRT/VTT available · optional local speech engine not configured")
            installed = status[1] if status else {}
            self.vision_status.setText("Available" if vision in installed else "Model missing" if status else "Server unavailable")
            self.text_status.setText("Available" if text in installed else "Model missing" if status else "Server unavailable")
            if not status:
                self.connection.setText(error + ("" if installed_exe else " · Install at ollama.com/download"))
                return
            self.connection.setText(f"Connected · Ollama {status[0]} · {len(installed)} installed models")
            for combo, key, saved, choices in zip((self.vision, self.text), ("vision", "text"), (vision, text),
                                                  model_choices(installed, vision, text)):
                combo.blockSignals(True)
                combo.clear()
                combo.addItems(list(dict.fromkeys([saved, *choices])))
                combo.setCurrentText(saved)
                combo.blockSignals(False)
                self.store(key, saved)

        self.execute(work, done)

    def test(self, kind):
        self.results.setPlainText("Running local test…")
        vision, text = self.vision.currentText(), self.text.currentText()

        def work(progress):
            version, installed = local_ai.discover()
            results = [f"Local Ollama {version} · {len(installed)} installed models"]
            if kind in ("vision", "all"):
                if vision not in installed:
                    raise ValueError(f"Install the selected vision model: {vision}")
                local_ai.release_model(text)
                results.append(ai_diagnostic.test_vision(vision))
            if kind in ("text", "all"):
                if text not in installed:
                    raise ValueError(f"Install the selected text model: {text}")
                local_ai.release_model(vision)
                results.append(ai_diagnostic.test_text(text))
            return "\n\n".join(results)

        self.execute(work, self.results.setPlainText)
