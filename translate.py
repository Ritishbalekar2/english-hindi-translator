# translate_pyqt.py
"""
PyQt5 GUI Translator (English <-> Hindi)
- Uses Helsinki-NLP models (opus-mt-en-hi and opus-mt-hi-en)
- Preserves your sentence-splitting and chunking logic
- Loads models in background threads and allows unloading (deleting) them
"""

import re
import sys
import traceback
from functools import partial

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

from PyQt5.QtCore import Qt, QObject, pyqtSignal, QThread
from PyQt5.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QTextEdit, QComboBox, QMessageBox,
    QProgressBar, QGroupBox
)

# Model names
EN_TO_HI = "Helsinki-NLP/opus-mt-en-hi"
HI_TO_EN = "Helsinki-NLP/opus-mt-hi-en"

# -------------------------
# Text processing utilities
# -------------------------
def split_into_sentences(text: str):
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    return [s for s in sentences if s]

def make_chunks(sentences, max_chars=400):
    chunks, current = [], ""
    for s in sentences:
        if len(current) + len(s) + 1 <= max_chars:
            current = (current + " " + s).strip() if current else s
        else:
            chunks.append(current)
            current = s
    if current:
        chunks.append(current)
    return chunks

def translate_chunked(text, model, tokenizer, device):
    # Break text into chunks and translate each
    sentences = split_into_sentences(text)
    chunks = make_chunks(sentences, max_chars=400)
    translations = []
    for ch in chunks:
        inputs = tokenizer([ch], return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            out = model.generate(**inputs, max_length=512, num_beams=4, early_stopping=True)
        translations.append(tokenizer.batch_decode(out, skip_special_tokens=True)[0])
    return " ".join(translations)

# -------------------------
# Worker threads
# -------------------------
class ModelLoadWorker(QObject):
    finished = pyqtSignal(object, object, str)  # model, tokenizer, message
    error = pyqtSignal(str)

    def __init__(self, direction, device_str):
        super().__init__()
        self.direction = direction
        self.device_str = device_str

    def run(self):
        try:
            if self.direction == "en-hi":
                tokenizer = AutoTokenizer.from_pretrained(EN_TO_HI)
                model = AutoModelForSeq2SeqLM.from_pretrained(EN_TO_HI).to(self.device_str)
            else:
                tokenizer = AutoTokenizer.from_pretrained(HI_TO_EN)
                model = AutoModelForSeq2SeqLM.from_pretrained(HI_TO_EN).to(self.device_str)
            self.finished.emit(model, tokenizer, "Model loaded successfully")
        except Exception as e:
            tb = traceback.format_exc()
            self.error.emit(str(e) + "\n\n" + tb)

class TranslateWorker(QObject):
    finished = pyqtSignal(str)
    progress = pyqtSignal(int)  # integer 0..100
    error = pyqtSignal(str)

    def __init__(self, text, model, tokenizer, device_str):
        super().__init__()
        self.text = text
        self.model = model
        self.tokenizer = tokenizer
        self.device_str = device_str

    def run(self):
        try:
            # For simple progress, update per chunk
            sentences = split_into_sentences(self.text)
            chunks = make_chunks(sentences, max_chars=400)
            translated_chunks = []
            total = max(len(chunks), 1)
            for i, ch in enumerate(chunks):
                inputs = self.tokenizer([ch], return_tensors="pt", padding=True).to(self.device_str)
                with torch.no_grad():
                    out = self.model.generate(**inputs, max_length=512, num_beams=4, early_stopping=True)
                translated_chunks.append(self.tokenizer.batch_decode(out, skip_special_tokens=True)[0])
                pct = int((i + 1) / total * 100)
                self.progress.emit(pct)
            self.finished.emit(" ".join(translated_chunks))
        except Exception as e:
            tb = traceback.format_exc()
            self.error.emit(str(e) + "\n\n" + tb)

# -------------------------
# Main Window
# -------------------------
class TranslatorWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Translator - English ⇄ Hindi (PyQt5)")
        self.setMinimumSize(800, 600)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # but we pass device as torch.device or "cpu"/"cuda": model.to(self.device) already done in load
        self.device_str = self.device

        self.model = None
        self.tokenizer = None
        self.model_direction = None

        self._init_ui()

        # threads references so we can keep them alive
        self._threads = []

    def _init_ui(self):
        layout = QVBoxLayout()

        # Top controls
        top_box = QGroupBox("Controls")
        tlayout = QHBoxLayout()

        tlayout.addWidget(QLabel("Direction:"))
        self.direction_combo = QComboBox()
        self.direction_combo.addItems(["en-hi", "hi-en"])
        tlayout.addWidget(self.direction_combo)

        self.load_btn = QPushButton("Load Model")
        self.load_btn.clicked.connect(self.on_load_model)
        tlayout.addWidget(self.load_btn)

        self.unload_btn = QPushButton("Unload Model")
        self.unload_btn.clicked.connect(self.on_unload_model)
        self.unload_btn.setEnabled(False)
        tlayout.addWidget(self.unload_btn)

        self.translate_btn = QPushButton("Translate")
        self.translate_btn.clicked.connect(self.on_translate)
        self.translate_btn.setEnabled(False)
        tlayout.addWidget(self.translate_btn)

        self.clear_btn = QPushButton("Clear")
        self.clear_btn.clicked.connect(self.on_clear)
        tlayout.addWidget(self.clear_btn)

        self.exit_btn = QPushButton("Exit")
        self.exit_btn.clicked.connect(self.close)
        tlayout.addWidget(self.exit_btn)

        top_box.setLayout(tlayout)
        layout.addWidget(top_box)

        # Input text
        layout.addWidget(QLabel("Input Text:"))
        self.input_edit = QTextEdit()
        self.input_edit.setPlaceholderText("Paste or type text to translate...")
        layout.addWidget(self.input_edit, stretch=3)

        # Progress / status
        status_layout = QHBoxLayout()
        self.progress = QProgressBar()
        self.progress.setValue(0)
        self.status_label = QLabel(f"Device: {self.device.type}    Ready")
        status_layout.addWidget(self.progress, stretch=3)
        status_layout.addWidget(self.status_label, stretch=2)
        layout.addLayout(status_layout)

        # Output text
        layout.addWidget(QLabel("Translation:"))
        self.output_edit = QTextEdit()
        self.output_edit.setReadOnly(False)  # allow editing the result
        layout.addWidget(self.output_edit, stretch=3)

        self.setLayout(layout)

    # -------------------------
    # Actions
    # -------------------------
    def on_load_model(self):
        direction = self.direction_combo.currentText()
        self.status_label.setText(f"Loading model ({direction}) ...")
        self.load_btn.setEnabled(False)
        # run background worker
        worker = ModelLoadWorker(direction, self.device_str)
        thread = QThread()
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.finished.connect(self._on_model_loaded)
        worker.error.connect(self._on_model_load_error)
        # cleanup
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        worker.error.connect(thread.quit)
        worker.error.connect(worker.deleteLater)

        self._threads.append(thread)
        thread.start()

    def _on_model_loaded(self, model, tokenizer, message):
        # save model and tokenizer
        self.model = model
        self.tokenizer = tokenizer
        self.model_direction = self.direction_combo.currentText()
        self.status_label.setText(message + f"   ({self.model_direction} on {self.device.type})")
        self.load_btn.setEnabled(True)
        self.unload_btn.setEnabled(True)
        self.translate_btn.setEnabled(True)
        self.progress.setValue(0)

    def _on_model_load_error(self, err):
        self.status_label.setText("Model load failed")
        QMessageBox.critical(self, "Model Load Error", f"Failed to load model:\n\n{err}")
        self.load_btn.setEnabled(True)
        self.progress.setValue(0)

    def on_unload_model(self):
        if self.model is None:
            return
        # Delete references and free GPU memory
        try:
            del self.model
            del self.tokenizer
        except Exception:
            pass
        self.model = None
        self.tokenizer = None
        # attempt to clear CUDA cache if available
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
        self.status_label.setText("Model unloaded. Ready")
        self.unload_btn.setEnabled(False)
        self.translate_btn.setEnabled(False)
        self.progress.setValue(0)

    def on_translate(self):
        text = self.input_edit.toPlainText().strip()
        if not text:
            QMessageBox.information(self, "No input", "Please enter some text to translate.")
            return
        if self.model is None or self.tokenizer is None:
            QMessageBox.warning(self, "Model not loaded", "Please load a model first.")
            return
        # if model direction changed since loading, warn
        cur_dir = self.direction_combo.currentText()
        if cur_dir != self.model_direction:
            res = QMessageBox.question(
                self, "Direction mismatch",
                "You changed the direction since loading the model. Load the correct model or continue?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes
            )
            if res == QMessageBox.Yes:
                # proceed with loaded model (user accepts)
                pass
            else:
                return

        # run translation in background
        self.translate_btn.setEnabled(False)
        self.status_label.setText("Translating...")
        worker = TranslateWorker(text, self.model, self.tokenizer, self.device_str)
        thread = QThread()
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.finished.connect(self._on_translate_finished)
        worker.progress.connect(self._on_translate_progress)
        worker.error.connect(self._on_translate_error)
        # cleanup
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        worker.error.connect(thread.quit)
        worker.error.connect(worker.deleteLater)

        self._threads.append(thread)
        thread.start()

    def _on_translate_progress(self, pct):
        self.progress.setValue(pct)
        self.status_label.setText(f"Translating... {pct}%")

    def _on_translate_finished(self, result_text):
        self.output_edit.setPlainText(result_text)
        self.progress.setValue(100)
        self.status_label.setText("Translation complete ✔")
        self.translate_btn.setEnabled(True)

    def _on_translate_error(self, err):
        self.status_label.setText("Translation failed")
        QMessageBox.critical(self, "Translation Error", f"Error during translation:\n\n{err}")
        self.translate_btn.setEnabled(True)
        self.progress.setValue(0)

    def on_clear(self):
        self.input_edit.clear()
        self.output_edit.clear()
        self.progress.setValue(0)
        self.status_label.setText("Ready")

    # override closeEvent to ensure threads are stopped
    def closeEvent(self, event):
        # try to quit threads
        for t in self._threads:
            try:
                t.quit()
                t.wait(200)
            except Exception:
                pass
        event.accept()

# -------------------------
# Run
# -------------------------
def main():
    app = QApplication(sys.argv)
    win = TranslatorWindow()
    win.show()
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()

