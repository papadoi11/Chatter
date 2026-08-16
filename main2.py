import sys
import os
import re
import json
import shutil
import subprocess
from pathlib import Path
from datetime import datetime
from urllib import request as urllib_request

import numpy as np
import sounddevice as sd
import soundfile as sf

from faster_whisper import WhisperModel

from PySide6.QtCore import (
    Qt,
    QThread,
    Signal,
    QTimer,
    QUrl,
    QRectF,
)
from PySide6.QtGui import (
    QFont,
    QColor,
    QPainter,
    QPen,
    QBrush,
    QDragEnterEvent,
    QDropEvent,
    QDesktopServices,
    QAction,
)
from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QPushButton,
    QLabel,
    QTextEdit,
    QFileDialog,
    QMessageBox,
    QProgressBar,
    QComboBox,
    QGroupBox,
    QSlider,
    QListWidget,
    QListWidgetItem,
    QLineEdit,
    QSplitter,
    QFrame,
    QSizePolicy,
    QCheckBox,
    QMenu,
)
from PySide6.QtMultimedia import (
    QMediaPlayer,
    QAudioOutput,
)


# ============================================================
# APPLICATION CONFIGURATION
# ============================================================

APP_NAME = "Chatter"

BASE_DIR = Path(__file__).resolve().parent

RECORDINGS_DIR = BASE_DIR / "recordings"
TRANSCRIPTS_DIR = BASE_DIR / "transcripts"
CONVERTED_DIR = BASE_DIR / "converted"
HISTORY_FILE = BASE_DIR / "history.json"

for directory in (
    RECORDINGS_DIR,
    TRANSCRIPTS_DIR,
    CONVERTED_DIR,
):
    directory.mkdir(exist_ok=True)


SUPPORTED_EXTENSIONS = {
    ".wav",
    ".mp3",
    ".m4a",
    ".mp4",
    ".flac",
    ".ogg",
    ".oga",
    ".opus",
    ".aac",
    ".wma",
    ".aiff",
    ".aif",
    ".webm",
    ".mkv",
}


# ============================================================
# AUDIO HELPERS
# ============================================================


def ffmpeg_available():
    return shutil.which("ffmpeg") is not None


def ffprobe_available():
    return shutil.which("ffprobe") is not None


def format_time(seconds: float | int) -> str:
    seconds = max(0.0, float(seconds))

    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60

    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:05.2f}"

    return f"{minutes:02d}:{secs:05.2f}"


def format_srt_time(seconds: float | int) -> str:
    seconds = max(0.0, float(seconds))

    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    whole_seconds = int(seconds % 60)
    milliseconds = int(round((seconds - int(seconds)) * 1000))

    if milliseconds >= 1000:
        milliseconds = 0
        whole_seconds += 1

    return (
        f"{hours:02d}:"
        f"{minutes:02d}:"
        f"{whole_seconds:02d},"
        f"{milliseconds:03d}"
    )


def format_vtt_time(seconds: float | int) -> str:
    seconds = max(0.0, float(seconds))

    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    whole_seconds = int(seconds % 60)
    milliseconds = int(round((seconds - int(seconds)) * 1000))

    if milliseconds >= 1000:
        milliseconds = 0
        whole_seconds += 1

    return (
        f"{hours:02d}:"
        f"{minutes:02d}:"
        f"{whole_seconds:02d}."
        f"{milliseconds:03d}"
    )


def audio_file_is_supported(filename: str) -> bool:
    return Path(filename).suffix.lower() in SUPPORTED_EXTENSIONS


def get_audio_duration(filename: str) -> float:
    """
    Try SoundFile first, then ffprobe.
    """

    try:
        info = sf.info(str(filename))
        return float(info.duration)
    except Exception:
        pass

    if ffprobe_available():

        try:
            result = subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-show_entries",
                    "format=duration",
                    "-of",
                    "default=noprint_wrappers=1:nokey=1",
                    str(filename),
                ],
                capture_output=True,
                text=True,
                check=True,
            )

            return float(result.stdout.strip())

        except Exception:
            pass

    return 0.0


def get_audio_metadata(filename: str) -> str:
    """
    Return human-readable audio metadata.
    """

    try:

        info = sf.info(str(filename))

        return (
            f"Format: {info.format}\n"
            f"Samplerate: {info.samplerate:,} Hz\n"
            f"Channels: {info.channels}\n"
            f"Duration: {info.duration:.2f} seconds"
        )

    except Exception:
        pass

    if ffprobe_available():

        try:

            result = subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-show_entries",
                    "stream=codec_name,sample_rate,channels:"
                    "format=duration,format_name",
                    "-of",
                    "default=noprint_wrappers=1",
                    str(filename),
                ],
                capture_output=True,
                text=True,
                check=True,
            )

            return result.stdout.strip()

        except Exception:
            pass

    return "Audio metadata unavailable."


def convert_audio_for_whisper(filename: str) -> str:
    """
    Convert arbitrary audio formats into a standard WAV file.

    Whisper can handle many formats directly, but conversion gives
    Chatter a predictable 16 kHz mono PCM input.
    """

    source = Path(filename)

    output_name = (
        source.stem
        + "_"
        + str(abs(hash(str(source))))[:8]
        + ".wav"
    )

    output_file = CONVERTED_DIR / output_name

    if output_file.exists():
        return str(output_file)

    if not ffmpeg_available():
        return str(filename)

    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(source),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-sample_fmt",
        "s16",
        str(output_file),
    ]

    try:

        subprocess.run(
            command,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            check=True,
        )

        return str(output_file)

    except subprocess.CalledProcessError as error:

        raise RuntimeError(
            "FFmpeg could not convert the audio file.\n\n"
            + error.stderr[-2000:]
        )


def convert_wav_to_mp3(wav_path: str) -> str:
    """
    Convert a WAV file to MP3 using ffmpeg and remove the original WAV.
    Returns the path to the MP3 file.
    """
    source = Path(wav_path)

    if source.suffix.lower() != ".wav":
        raise RuntimeError("Source is not a WAV file")

    mp3_name = source.stem + ".mp3"
    mp3_path = source.parent / mp3_name

    if mp3_path.exists():
        return str(mp3_path)

    if not ffmpeg_available():
        raise RuntimeError("ffmpeg is required to convert to MP3")

    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(source),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "44100",
        "-b:a",
        "192k",
        str(mp3_path),
    ]

    try:
        subprocess.run(
            command,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            check=True,
        )

        try:
            source.unlink()
        except Exception:
            # Non-fatal if deletion fails
            pass

        return str(mp3_path)

    except subprocess.CalledProcessError as error:
        raise RuntimeError(
            "FFmpeg could not convert WAV to MP3.\n\n" + error.stderr[-2000:]
        )


def load_waveform_data(filename: str, max_points: int = 1200) -> tuple[np.ndarray, float]:
    """
    Load audio samples for waveform visualization.

    SoundFile handles WAV/FLAC/etc. directly.
    For other formats FFmpeg converts the file temporarily.
    """

    temp_file = None
    working_file = filename

    try:

        try:

            data, sample_rate = sf.read(
                str(working_file),
                dtype="float32",
                always_2d=True,
            )

        except Exception:

            if not ffmpeg_available():
                return np.zeros(max_points), 0.0

            converted = convert_audio_for_whisper(
                working_file
            )

            temp_file = converted

            data, sample_rate = sf.read(
                converted,
                dtype="float32",
                always_2d=True,
            )

        if data.size == 0:
            return np.zeros(max_points), 0.0

        mono = np.mean(data, axis=1)

        if len(mono) > max_points:

            block_size = len(mono) // max_points

            usable_length = block_size * max_points

            trimmed = mono[:usable_length]

            reshaped = trimmed.reshape(
                max_points,
                block_size,
            )

            peaks = np.max(
                np.abs(reshaped),
                axis=1,
            )

            return peaks, len(mono) / sample_rate

        peaks = np.abs(mono)

        if len(peaks) < max_points:

            result = np.zeros(max_points)

            result[:len(peaks)] = peaks

            return result, len(mono) / sample_rate

        return peaks, len(mono) / sample_rate

    except Exception:

        return np.zeros(max_points), 0.0


# ============================================================
# WAVEFORM WIDGET
# ============================================================

class WaveformWidget(QWidget):

    position_clicked = Signal(float)

    def __init__(self):
        super().__init__()

        self.samples = np.zeros(100)
        self.duration = 0.0
        self.position = 0.0

        self.setMinimumHeight(150)
        self.setSizePolicy(
            QSizePolicy.Expanding,
            QSizePolicy.Fixed,
        )

        self.setStyleSheet(
            "background-color: #10151c;"
        )

    def set_audio(self, samples, duration):

        self.samples = samples
        self.duration = duration
        self.position = 0.0

        self.update()

    def set_position(self, seconds):

        self.position = max(
            0.0,
            min(seconds, self.duration),
        )

        self.update()

    def mousePressEvent(self, event):

        if (
            event.button() == Qt.LeftButton
            and self.duration > 0
        ):

            ratio = event.position().x() / max(
                1,
                self.width(),
            )

            ratio = max(
                0.0,
                min(1.0, ratio),
            )

            seconds = ratio * self.duration

            self.position_clicked.emit(seconds)

    def paintEvent(self, event):

        painter = QPainter(self)
        painter.setRenderHint(
            QPainter.Antialiasing
        )

        rect = QRectF(self.rect())

        painter.fillRect(
            rect,
            QColor("#10151c"),
        )

        if self.samples.size == 0:
            return

        width = self.width()
        height = self.height()

        center_y = height / 2

        bar_width = max(
            1.0,
            width / len(self.samples),
        )

        for index, value in enumerate(
            self.samples
        ):

            x = index * bar_width

            amplitude = max(
                2.0,
                float(value) * height * 0.42,
            )

            if (
                self.duration > 0
                and (
                    index / len(self.samples)
                )
                <= (
                    self.position
                    / self.duration
                )
            ):

                color = QColor("#45d483")

            else:

                color = QColor("#3b6f62")

            painter.setPen(
                QPen(
                    color,
                    max(1.0, bar_width * 0.65),
                )
            )

            painter.drawLine(
                int(x),
                int(center_y - amplitude),
                int(x),
                int(center_y + amplitude),
            )

        if self.duration > 0:

            x = (
                self.position
                / self.duration
                * width
            )

            painter.setPen(
                QPen(
                    QColor("#ffffff"),
                    2,
                )
            )

            painter.drawLine(
                int(x),
                0,
                int(x),
                height,
            )


# ============================================================
# RECORDING THREAD
# ============================================================

class RecordingThread(QThread):

    recording_finished = Signal(str)
    recording_error = Signal(str)
    level_changed = Signal(float)

    def __init__(self):

        super().__init__()

        self.sample_rate = 16000
        self.channels = 1

        self.frames = []
        self.running = False

    def run(self):

        try:

            self.frames = []
            self.running = True

            def callback(
                indata,
                frames,
                time_info,
                status,
            ):

                if status:
                    print(status)

                if self.running:

                    self.frames.append(
                        indata.copy()
                    )

                    level = float(
                        np.sqrt(
                            np.mean(
                                indata ** 2
                            )
                        )
                    )

                    self.level_changed.emit(
                        min(1.0, level * 8)
                    )

            with sd.InputStream(
                samplerate=self.sample_rate,
                channels=self.channels,
                dtype="float32",
                callback=callback,
            ):

                while self.running:
                    self.msleep(50)

            if not self.frames:
                raise RuntimeError(
                    "No audio was captured."
                )

            audio = np.concatenate(
                self.frames,
                axis=0,
            )

            timestamp = datetime.now().strftime(
                "%Y%m%d_%H%M%S"
            )

            output_file = (
                RECORDINGS_DIR
                / f"recording_{timestamp}.wav"
            )

            sf.write(
                str(output_file),
                audio,
                self.sample_rate,
            )

            self.recording_finished.emit(
                str(output_file)
            )

        except Exception as error:

            self.recording_error.emit(
                str(error)
            )

    def stop_recording(self):

        self.running = False


# ============================================================
# TRANSCRIPTION THREAD
# ============================================================

class TranscriptionThread(QThread):

    status_changed = Signal(str)

    segment_ready = Signal(dict)

    transcription_finished = Signal(
        list,
        str,
    )

    transcription_error = Signal(str)

    def __init__(
        self,
        audio_files,
        model_name,
        device,
        compute_type,
    ):

        super().__init__()

        self.audio_files = audio_files
        self.model_name = model_name
        self.device = device
        self.compute_type = compute_type

    def run(self):

        try:

            self.status_changed.emit(
                f"Loading Whisper model: "
                f"{self.model_name}"
            )

            model = WhisperModel(
                self.model_name,
                device=self.device,
                compute_type=self.compute_type,
            )

            all_results = []

            for file_index, audio_file in enumerate(
                self.audio_files,
                start=1,
            ):

                self.status_changed.emit(
                    f"Preparing audio "
                    f"{file_index}/{len(self.audio_files)}: "
                    f"{Path(audio_file).name}"
                )

                whisper_file = (
                    convert_audio_for_whisper(
                        audio_file
                    )
                )

                self.status_changed.emit(
                    f"Transcribing "
                    f"{file_index}/{len(self.audio_files)}: "
                    f"{Path(audio_file).name}"
                )

                segments, info = model.transcribe(
                    whisper_file,
                    beam_size=5,
                    vad_filter=True,
                    condition_on_previous_text=True,
                )

                file_segments = []

                for segment in segments:

                    text = segment.text.strip()

                    if not text:
                        continue

                    result = {
                        "start": float(
                            segment.start
                        ),
                        "end": float(
                            segment.end
                        ),
                        "text": text,
                        "file": str(audio_file),
                        "language": info.language,
                    }

                    file_segments.append(
                        result
                    )

                    self.segment_ready.emit(
                        result
                    )

                all_results.append({
                    "file": str(audio_file),
                    "language": info.language,
                    "segments": file_segments,
                })

            self.transcription_finished.emit(
                all_results,
                self.model_name,
            )

        except Exception as error:

            self.transcription_error.emit(
                str(error)
            )


# ============================================================
# MAIN WINDOW
# ============================================================

class ChatterWindow(QMainWindow):

    def __init__(self):

        super().__init__()

        self.setWindowTitle(
            "Chatter - Audio Transcriber"
        )

        self.resize(
            1250,
            850,
        )

        self.setAcceptDrops(True)

        self.current_audio_file = None
        self.local_ai_endpoint = "http://127.0.0.1:8000/chatter/transcript"

        self.recording_thread = None
        self.transcription_thread = None

        self.transcription_results = []
        self.current_segments = []

        self.history = self.load_history()

        self.audio_output = QAudioOutput()

        self.player = QMediaPlayer()

        self.player.setAudioOutput(
            self.audio_output
        )

        self.player.positionChanged.connect(
            self.player_position_changed
        )

        self.player.durationChanged.connect(
            self.player_duration_changed
        )

        self.player.playbackStateChanged.connect(
            self.playback_state_changed
        )

        self.recording_seconds = 0

        self.recording_timer = QTimer(self)

        self.recording_timer.timeout.connect(
            self.update_recording_timer
        )

        self.build_ui()

        self.apply_styles()

    # ========================================================
    # UI
    # ========================================================

    def build_ui(self):

        central = QWidget()

        self.setCentralWidget(
            central
        )

        root_layout = QVBoxLayout(
            central
        )

        # ----------------------------------------------------
        # Header
        # ----------------------------------------------------

        title = QLabel("CHATTER")

        title.setFont(
            QFont(
                "Ubuntu",
                28,
                QFont.Bold,
            )
        )

        title.setAlignment(
            Qt.AlignCenter
        )

        subtitle = QLabel(
            "Local AI Audio Transcription"
        )

        subtitle.setAlignment(
            Qt.AlignCenter
        )

        root_layout.addWidget(title)
        root_layout.addWidget(subtitle)

        # ----------------------------------------------------
        # Main splitter
        # ----------------------------------------------------

        splitter = QSplitter(
            Qt.Horizontal
        )

        # ====================================================
        # LEFT SIDE
        # ====================================================

        left_panel = QWidget()

        left_layout = QVBoxLayout(
            left_panel
        )

        # ----------------------------------------------------
        # Audio group
        # ----------------------------------------------------

        audio_group = QGroupBox(
            "AUDIO"
        )

        audio_layout = QVBoxLayout(
            audio_group
        )

        self.file_label = QLabel(
            "No audio file selected."
        )

        self.file_label.setWordWrap(
            True
        )

        # Enable custom context menu on file label
        self.file_label.setContextMenuPolicy(Qt.CustomContextMenu)
        self.file_label.customContextMenuRequested.connect(self.file_context_menu)

        audio_layout.addWidget(
            self.file_label
        )

        self.waveform = WaveformWidget()

        self.waveform.position_clicked.connect(
            self.seek_audio
        )

        audio_layout.addWidget(
            self.waveform
        )

        # ----------------------------------------------------
        # Time
        # ----------------------------------------------------

        time_layout = QHBoxLayout()

        self.current_time_label = QLabel(
            "00:00.00"
        )

        self.total_time_label = QLabel(
            "00:00.00"
        )

        time_layout.addWidget(
            self.current_time_label
        )

        time_layout.addStretch()

        time_layout.addWidget(
            self.total_time_label
        )

        audio_layout.addLayout(
            time_layout
        )

        # ----------------------------------------------------
        # Audio controls
        # ----------------------------------------------------

        controls = QHBoxLayout()

        self.record_button = QPushButton(
            "● Record"
        )

        self.record_button.clicked.connect(
            self.toggle_recording
        )

        self.open_button = QPushButton(
            "Open"
        )

        self.open_button.clicked.connect(
            self.open_audio
        )

        self.play_button = QPushButton(
            "▶ Play"
        )

        self.play_button.clicked.connect(
            self.play_audio
        )

        self.pause_button = QPushButton(
            "Ⅱ Pause"
        )

        self.pause_button.clicked.connect(
            self.pause_audio
        )

        self.stop_button = QPushButton(
            "■ Stop"
        )

        self.stop_button.clicked.connect(
            self.stop_audio
        )

        controls.addWidget(
            self.record_button
        )

        controls.addWidget(
            self.open_button
        )

        controls.addWidget(
            self.play_button
        )

        controls.addWidget(
            self.pause_button
        )

        controls.addWidget(
            self.stop_button
        )

        # Additional: Save format selection and convert/open-recordings
        self.save_format_combo = QComboBox()
        self.save_format_combo.addItems(["WAV", "MP3"])
        self.save_format_combo.setCurrentText("WAV")

        self.convert_button = QPushButton("Convert to MP3")
        self.convert_button.clicked.connect(self.convert_current_to_mp3)

        self.delete_button = QPushButton("Delete")
        self.delete_button.clicked.connect(self.delete_current_audio_file)

        self.open_recordings_button = QPushButton("Open Recordings Folder")
        self.open_recordings_button.clicked.connect(self.open_recordings_folder)

        controls.addWidget(self.save_format_combo)
        controls.addWidget(self.convert_button)
        controls.addWidget(self.delete_button)
        controls.addWidget(self.open_recordings_button)

        audio_layout.addLayout(
            controls
        )

        # ----------------------------------------------------
        # Recording timer
        # ----------------------------------------------------

        self.recording_label = QLabel(
            "Ready"
        )

        self.recording_label.setAlignment(
            Qt.AlignCenter
        )

        audio_layout.addWidget(
            self.recording_label
        )

        left_layout.addWidget(
            audio_group
        )

        # ----------------------------------------------------
        # Audio metadata
        # ----------------------------------------------------

        metadata_group = QGroupBox(
            "Audio Information"
        )

        metadata_layout = QVBoxLayout(
            metadata_group
        )

        self.metadata_label = QLabel(
            "No audio loaded."
        )

        self.metadata_label.setWordWrap(
            True
        )

        metadata_layout.addWidget(
            self.metadata_label
        )

        left_layout.addWidget(
            metadata_group
        )

        # ----------------------------------------------------
        # Whisper settings
        # ----------------------------------------------------

        settings_group = QGroupBox(
            "Transcription Settings"
        )

        settings_layout = QGridLayout(
            settings_group
        )

        settings_layout.addWidget(
            QLabel("Model:"),
            0,
            0,
        )

        self.model_combo = QComboBox()

        self.model_combo.addItems([
            "tiny",
            "base",
            "small",
            "medium",
            "large-v3",
        ])

        self.model_combo.setCurrentText(
            "small"
        )

        settings_layout.addWidget(
            self.model_combo,
            0,
            1,
        )

        settings_layout.addWidget(
            QLabel("Device:"),
            1,
            0,
        )

        self.device_combo = QComboBox()

        self.device_combo.addItems([
            "CPU",
            "GPU",
        ])

        settings_layout.addWidget(
            self.device_combo,
            1,
            1,
        )

        settings_layout.addWidget(
            QLabel("Precision:"),
            2,
            0,
        )

        self.precision_combo = QComboBox()

        self.precision_combo.addItems([
            "int8",
            "float16",
            "float32",
        ])

        self.precision_combo.setCurrentText(
            "int8"
        )

        settings_layout.addWidget(
            self.precision_combo,
            2,
            1,
        )

        self.auto_transcribe_checkbox = QCheckBox(
            "Automatically transcribe after recording"
        )

        self.auto_transcribe_checkbox.setChecked(
            True
        )

        settings_layout.addWidget(
            self.auto_transcribe_checkbox,
            3,
            0,
            1,
            2,
        )

        settings_layout.addWidget(
            QLabel("Local AI URL:"),
            4,
            0,
        )

        self.local_ai_endpoint_input = QLineEdit(
            self.local_ai_endpoint
        )
        self.local_ai_endpoint_input.setPlaceholderText(
            "http://127.0.0.1:8000/chatter/transcript"
        )
        settings_layout.addWidget(
            self.local_ai_endpoint_input,
            4,
            1,
        )

        left_layout.addWidget(
            settings_group
        )

        # ----------------------------------------------------
        # Transcribe
        # ----------------------------------------------------

        self.transcribe_button = QPushButton(
            "📝  Transcribe Audio"
        )

        self.transcribe_button.setMinimumHeight(
            48
        )

        self.transcribe_button.clicked.connect(
            self.transcribe_audio
        )

        left_layout.addWidget(
            self.transcribe_button
        )

        self.progress = QProgressBar()

        self.progress.setRange(
            0,
            0,
        )

        self.progress.hide()

        left_layout.addWidget(
            self.progress
        )

        # ====================================================
        # RIGHT SIDE
        # ====================================================

        right_panel = QWidget()

        right_layout = QVBoxLayout(
            right_panel
        )

        # ----------------------------------------------------
        # Transcription header
        # ----------------------------------------------------

        transcript_header = QHBoxLayout()

        transcript_title = QLabel(
            "TRANSCRIPTION"
        )

        transcript_title.setFont(
            QFont(
                "Ubuntu",
                16,
                QFont.Bold,
            )
        )

        transcript_header.addWidget(
            transcript_title
        )

        transcript_header.addStretch()

        self.language_label = QLabel(
            "Language: —"
        )

        transcript_header.addWidget(
            self.language_label
        )

        right_layout.addLayout(
            transcript_header
        )

        # ----------------------------------------------------
        # Search
        # ----------------------------------------------------

        search_layout = QHBoxLayout()

        self.search_box = QLineEdit()

        self.search_box.setPlaceholderText(
            "Search transcription..."
        )

        self.search_box.textChanged.connect(
            self.search_transcription
        )

        search_layout.addWidget(
            self.search_box
        )

        self.clear_search_button = QPushButton(
            "Clear"
        )

        self.clear_search_button.clicked.connect(
            self.search_box.clear
        )

        search_layout.addWidget(
            self.clear_search_button
        )

        right_layout.addLayout(
            search_layout
        )

        # ----------------------------------------------------
        # Transcript text
        # ----------------------------------------------------

        self.transcription_text = QTextEdit()

        self.transcription_text.setReadOnly(
            True
        )

        self.transcription_text.setPlaceholderText(
            "Your transcription will appear here..."
        )

        right_layout.addWidget(
            self.transcription_text,
            stretch=1,
        )

        # ----------------------------------------------------
        # Export controls
        # ----------------------------------------------------

        export_layout = QHBoxLayout()

        self.copy_button = QPushButton(
            "Copy"
        )

        self.copy_button.clicked.connect(
            self.copy_transcription
        )

        self.send_to_ai_button = QPushButton(
            "Send to Local AI"
        )

        self.send_to_ai_button.clicked.connect(
            self.send_transcript_to_local_ai
        )

        self.save_txt_button = QPushButton(
            "Save TXT"
        )

        self.save_txt_button.clicked.connect(
            self.save_txt
        )

        self.save_srt_button = QPushButton(
            "Save SRT"
        )

        self.save_srt_button.clicked.connect(
            self.save_srt
        )

        self.save_vtt_button = QPushButton(
            "Save VTT"
        )

        self.save_vtt_button.clicked.connect(
            self.save_vtt
        )

        export_layout.addWidget(
            self.copy_button
        )

        export_layout.addWidget(
            self.send_to_ai_button
        )

        export_layout.addWidget(
            self.save_txt_button
        )

        export_layout.addWidget(
            self.save_srt_button
        )

        export_layout.addWidget(
            self.save_vtt_button
        )

        right_layout.addLayout(
            export_layout
        )

        # ----------------------------------------------------
        # History
        # ----------------------------------------------------

        history_group = QGroupBox(
            "Transcription History"
        )

        history_layout = QVBoxLayout(
            history_group
        )

        self.history_list = QListWidget()

        # enable custom context menu on history items
        self.history_list.setContextMenuPolicy(Qt.CustomContextMenu)
        self.history_list.customContextMenuRequested.connect(self.history_context_menu)

        self.history_list.itemClicked.connect(
            self.history_item_clicked
        )

        history_layout.addWidget(
            self.history_list
        )

        right_layout.addWidget(
            history_group
        )

        splitter.addWidget(
            left_panel
        )

        splitter.addWidget(
            right_panel
        )

        splitter.setSizes([
            480,
            770,
        ])

        root_layout.addWidget(
            splitter,
            stretch=1,
        )

        # ----------------------------------------------------
        # Status bar
        # ----------------------------------------------------

        self.status_label = QLabel(
            "Ready."
        )

        root_layout.addWidget(
            self.status_label
        )

        self.populate_history()

    # ========================================================
    # STYLES
    # ========================================================

    def apply_styles(self):

        self.setStyleSheet(
            """
            QMainWindow {
                background-color: #171b21;
                color: #eeeeee;
            }

            QWidget {
                color: #eeeeee;
                font-size: 13px;
            }

            QGroupBox {
                border: 1px solid #343b45;
                border-radius: 8px;
                margin-top: 10px;
                padding: 12px;
                font-weight: bold;
            }

            QGroupBox::title {
                subcontrol-origin: margin;
                left: 12px;
                padding: 0 5px;
            }

            QPushButton {
                background-color: #29313b;
                border: 1px solid #414b57;
                border-radius: 6px;
                padding: 8px 12px;
            }

            QPushButton:hover {
                background-color: #35404c;
            }

            QPushButton:pressed {
                background-color: #20262d;
            }

            QPushButton:disabled {
                color: #666666;
            }

            QMenu {
                background-color: #1b232c;
                color: #f2f4f6;
                border: 1px solid #3a4652;
                padding: 6px;
            }

            QMenu::item {
                padding: 8px 16px;
                color: #f2f4f6;
            }

            QMenu::item:selected {
                background-color: #2d3b49;
                color: #ffffff;
            }

            QLineEdit,
            QTextEdit,
            QListWidget,
            QComboBox {
                background-color: #10151c;
                border: 1px solid #343d48;
                border-radius: 5px;
                padding: 6px;
            }

            QProgressBar {
                border: 1px solid #343d48;
                border-radius: 4px;
                background-color: #10151c;
                height: 8px;
            }

            QProgressBar::chunk {
                background-color: #45d483;
            }

            QSlider::groove:horizontal {
                height: 4px;
                background: #39414b;
            }

            QSlider::handle:horizontal {
                width: 14px;
                margin: -5px 0;
                border-radius: 7px;
                background: #45d483;
            }
            """
        )

    # ========================================================
    # DRAG & DROP
    # ========================================================

    def dragEnterEvent(
        self,
        event: QDragEnterEvent,
    ):

        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(
        self,
        event: QDropEvent,
    ):

        files = []

        for url in event.mimeData().urls():

            path = url.toLocalFile()

            if (
                path
                and Path(path).suffix.lower()
                in SUPPORTED_EXTENSIONS
            ):

                files.append(path)

        if not files:
            QMessageBox.warning(
                self,
                "Unsupported File",
                "No supported audio files were found.",
            )

            return

        self.set_audio_file(
            files[0]
        )

        if len(files) > 1:

            self.status_label.setText(
                f"Loaded {files[0]}. "
                f"{len(files) - 1} additional "
                f"audio files are available for batch "
                f"processing if selected manually."
            )

    # ========================================================
    # OPEN AUDIO
    # ========================================================

    def open_audio(self):

        filters = (
            "Audio files "
            "("
            "*.wav *.mp3 *.m4a *.mp4 *.flac "
            "*.ogg *.oga *.opus *.aac *.wma "
            "*.aiff *.aif *.webm *.mkv"
            ");;"
            "All files (*)"
        )

        filename, _ = QFileDialog.getOpenFileName(
            self,
            "Open Audio File",
            "",
            filters,
        )

        if filename:

            self.set_audio_file(
                filename
            )

    def open_multiple_audio(self):

        filters = (
            "Audio files "
            "("
            "*.wav *.mp3 *.m4a *.mp4 *.flac "
            "*.ogg *.oga *.opus *.aac *.wma "
            "*.aiff *.aif *.webm *.mkv"
            ");;"
            "All files (*)"
        )

        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Select Audio Files",
            "",
            filters,
        )

        if files:
            self.transcribe_files(files)

    # ========================================================
    # SET AUDIO
    # ========================================================

    def set_audio_file(
        self,
        filename,
    ):

        filename = str(
            Path(filename).resolve()
        )

        self.current_audio_file = filename

        self.file_label.setText(
            f"🔊 {filename}"
        )

        self.metadata_label.setText(
            get_audio_metadata(filename)
        )

        self.load_waveform(
            filename
        )

        self.player.setSource(
            QUrl.fromLocalFile(
                filename
            )
        )

        self.transcription_text.clear()

        self.current_segments = []

        self.transcription_results = []

        self.language_label.setText(
            "Language: —"
        )

        self.status_label.setText(
            "Audio loaded and ready."
        )

        self.total_time_label.setText(
            format_time(
                get_audio_duration(
                    filename
                )
            )
        )

    # ========================================================
    # WAVEFORM
    # ========================================================

    def load_waveform(
        self,
        filename,
    ):

        self.status_label.setText(
            "Loading waveform..."
        )

        QApplication.processEvents()

        samples, duration = (
            load_waveform_data(
                filename
            )
        )

        self.waveform.set_audio(
            samples,
            duration,
        )

        self.status_label.setText(
            "Audio loaded and ready."
        )

    # ========================================================
    # RECORDING
    # ========================================================

    def toggle_recording(self):

        if self.recording_thread:

            if self.recording_thread.isRunning():

                self.stop_recording()

                return

        self.start_recording()

    def start_recording(self):

        self.stop_audio()

        self.recording_seconds = 0

        self.recording_label.setText(
            "● Recording: 00:00"
        )

        self.recording_button_set_state(
            True
        )

        self.recording_thread = (
            RecordingThread()
        )

        self.recording_thread.recording_finished.connect(
            self.recording_finished
        )

        self.recording_thread.recording_error.connect(
            self.recording_error
        )

        self.recording_thread.level_changed.connect(
            self.recording_level_changed
        )

        self.recording_thread.start()

        self.recording_timer.start(
            1000
        )

        self.status_label.setText(
            "Recording..."
        )

    def stop_recording(self):

        if self.recording_thread:

            self.recording_thread.stop_recording()

            self.recording_timer.stop()

            self.recording_label.setText(
                "Stopping recording..."
            )

    def recording_button_set_state(
        self,
        recording,
    ):

        if recording:

            self.record_button.setText(
                "■ Stop Recording"
            )

            self.open_button.setEnabled(
                False
            )

        else:

            self.record_button.setText(
                "● Record"
            )

            self.open_button.setEnabled(
                True
            )

    def update_recording_timer(self):

        self.recording_seconds += 1

        self.recording_label.setText(
            f"● Recording: "
            f"{format_time(self.recording_seconds)}"
        )

    def recording_level_changed(
        self,
        level,
    ):

        # Visually update the status while recording.
        bars = int(level * 20)

        meter = "▮" * bars

        self.status_label.setText(
            f"Recording... {meter}"
        )

    def recording_finished(
        self,
        filename,
    ):

        self.recording_timer.stop()

        self.recording_thread = None

        self.recording_button_set_state(
            False
        )

        self.recording_label.setText(
            "Recording complete."
        )

        # If user selected MP3 as desired save format, convert and remove WAV
        try:
            if self.save_format_combo.currentText() == "MP3" and filename.lower().endswith(".wav"):
                try:
                    mp3_path = convert_wav_to_mp3(filename)
                    self.set_audio_file(mp3_path)
                    self.status_label.setText(f"Saved MP3: {mp3_path}")
                except Exception as e:
                    # conversion failed; still load wav
                    self.set_audio_file(filename)
                    QMessageBox.warning(self, "Conversion Failed", str(e))
            else:
                self.set_audio_file(filename)
        except Exception:
            # Fallback
            self.set_audio_file(filename)

        if self.auto_transcribe_checkbox.isChecked():

            QTimer.singleShot(
                500,
                self.transcribe_audio,
            )

    def recording_error(
        self,
        message,
    ):

        self.recording_timer.stop()

        self.recording_thread = None

        self.recording_button_set_state(
            False
        )

        QMessageBox.critical(
            self,
            "Recording Error",
            message,
        )

        self.status_label.setText(
            "Recording failed."
        )

    # ========================================================
    # PLAYBACK
    # ========================================================

    def play_audio(self):

        if not self.current_audio_file:
            return

        if self.player.source().isEmpty():

            self.player.setSource(
                QUrl.fromLocalFile(
                    self.current_audio_file
                )
            )

        self.player.play()

        self.status_label.setText(
            "Playing audio..."
        )

    def pause_audio(self):

        self.player.pause()

        self.status_label.setText(
            "Playback paused."
        )

    def stop_audio(self):

        self.player.stop()

        self.waveform.set_position(
            0
        )

        self.current_time_label.setText(
            "00:00.00"
        )

        self.status_label.setText(
            "Playback stopped."
        )

    def player_position_changed(
        self,
        position,
    ):

        seconds = position / 1000.0

        self.current_time_label.setText(
            format_time(seconds)
        )

        self.waveform.set_position(
            seconds
        )

        self.highlight_segment(
            seconds
        )

    def player_duration_changed(
        self,
        duration,
    ):

        seconds = duration / 1000.0

        self.total_time_label.setText(
            format_time(seconds)
        )

    def playback_state_changed(
        self,
        state,
    ):

        if (
            state
            == QMediaPlayer.PlaybackState.PlayingState
        ):

            self.play_button.setText(
                "▶ Playing"
            )

        else:

            self.play_button.setText(
                "▶ Play"
            )

    def seek_audio(
        self,
        seconds,
    ):

        self.player.setPosition(
            int(seconds * 1000)
        )

        if (
            self.player.playbackState()
            != QMediaPlayer.PlaybackState.PlayingState
        ):

            self.player.play()

    # ========================================================
    # TRANSCRIPTION
    # ========================================================

    def transcribe_audio(self):

        if not self.current_audio_file:

            QMessageBox.warning(
                self,
                "No Audio",
                "Please record or open an audio file first.",
            )

            return

        self.transcribe_files([
            self.current_audio_file
        ])

    def transcribe_files(
        self,
        files,
    ):

        if self.transcription_thread:

            if self.transcription_thread.isRunning():

                QMessageBox.information(
                    self,
                    "Transcription In Progress",
                    "A transcription is already running.",
                )

                return

        model_name = (
            self.model_combo.currentText()
        )

        if (
            self.device_combo.currentText()
            == "GPU"
        ):

            device = "cuda"

            precision = (
                self.precision_combo.currentText()
            )

            if precision == "int8":
                compute_type = "int8_float16"
            else:
                compute_type = precision

        else:

            device = "cpu"
            compute_type = "int8"

        self.transcribe_button.setEnabled(
            False
        )

        self.record_button.setEnabled(
            False
        )

        self.open_button.setEnabled(
            False
        )

        self.progress.show()

        self.transcription_text.clear()

        self.current_segments = []

        self.transcription_results = []

        self.status_label.setText(
            "Starting transcription..."
        )

        self.transcription_thread = (
            TranscriptionThread(
                files,
                model_name,
                device,
                compute_type,
            )
        )

        self.transcription_thread.status_changed.connect(
            self.transcription_status_changed
        )

        self.transcription_thread.segment_ready.connect(
            self.segment_received
        )

        self.transcription_thread.transcription_finished.connect(
            self.transcription_finished
        )

        self.transcription_thread.transcription_error.connect(
            self.transcription_error
        )

        self.transcription_thread.start()

    def transcription_status_changed(
        self,
        message,
    ):

        self.status_label.setText(
            message
        )

    def segment_received(
        self,
        segment,
    ):

        self.current_segments.append(
            segment
        )

        start = format_time(
            segment["start"]
        )

        end = format_time(
            segment["end"]
        )

        text = segment["text"]

        self.transcription_text.append(
            f"[{start} → {end}] {text}"
        )

    def transcription_finished(
        self,
        results,
        model_name,
    ):

        self.transcription_results = (
            results
        )

        self.transcribe_button.setEnabled(
            True
        )

        self.record_button.setEnabled(
            True
        )

        self.open_button.setEnabled(
            True
        )

        self.progress.hide()

        all_segments = []

        languages = []

        for result in results:

            all_segments.extend(
                result["segments"]
            )

            if result["language"]:
                languages.append(
                    result["language"]
                )

        self.current_segments = (
            all_segments
        )

        if languages:

            unique_languages = list(
                dict.fromkeys(
                    languages
                )
            )

            self.language_label.setText(
                "Language: "
                + ", ".join(
                    unique_languages
                )
            )

        self.status_label.setText(
            f"Transcription complete — "
            f"{len(all_segments)} segments."
        )

        self.save_history(
            results,
            model_name,
        )

        self.populate_history()

    def transcription_error(
        self,
        message,
    ):

        self.transcribe_button.setEnabled(
            True
        )

        self.record_button.setEnabled(
            True
        )

        self.open_button.setEnabled(
            True
        )

        self.progress.hide()

        QMessageBox.critical(
            self,
            "Transcription Error",
            message,
        )

        self.status_label.setText(
            "Transcription failed."
        )

    # ========================================================
    # HIGHLIGHT / TIMESTAMP CLICK
    # ========================================================

    def highlight_segment(
        self,
        seconds,
    ):

        for segment in self.current_segments:

            if (
                segment["start"]
                <= seconds
                <= segment["end"]
            ):

                # We don't modify the text selection,
                # because doing so can interfere with search.
                return

    # ========================================================
    # SEARCH
    # ========================================================

    def search_transcription(
        self,
        text,
    ):

        if not text:

            self.transcription_text.setExtraSelections(
                []
            )

            return

        document = (
            self.transcription_text.document()
        )

        selections = []

        cursor = document.find(
            text
        )

        while not cursor.isNull():

            selection = QTextEdit.ExtraSelection()

            selection.cursor = cursor

            selection.format.setBackground(
                QColor("#5f4b00")
            )

            selection.format.setForeground(
                QColor("#ffffff")
            )

            selections.append(
                selection
            )

            cursor = document.find(
                text,
                cursor,
            )

        self.transcription_text.setExtraSelections(
            selections
        )

    # ========================================================
    # COPY
    # ========================================================

    def copy_transcription(self):

        text = (
            self.transcription_text.toPlainText()
        )

        if not text:

            QMessageBox.information(
                self,
                "Nothing to Copy",
                "There is no transcription to copy.",
            )

            return

        QApplication.clipboard().setText(
            text
        )

        self.status_label.setText(
            "Transcription copied to clipboard."
        )

    def send_transcript_to_local_ai(self):

        text = self.transcription_text.toPlainText().strip()

        if not text:
            QMessageBox.information(
                self,
                "Nothing to Send",
                "There is no transcription to forward to the local AI service.",
            )
            return

        endpoint = self.local_ai_endpoint_input.text().strip()
        if not endpoint:
            endpoint = self.local_ai_endpoint
        self.local_ai_endpoint = endpoint

        try:
            result = send_transcript_to_local_fastapi(
                text,
                self.current_audio_file,
                endpoint=endpoint,
            )

            self.status_label.setText(
                result.get("message", result.get("status", "Sent to local AI."))
            )

        except Exception as error:
            QMessageBox.critical(
                self,
                "Local AI Error",
                f"Could not send the transcript to the local FastAPI service.\n\n{error}",
            )
            self.status_label.setText("Local AI pipeline failed.")

    # ========================================================
    # EXPORT
    # ========================================================

    def save_txt(self):

        text = (
            self.transcription_text.toPlainText()
        )

        if not text:
            return

        filename, _ = QFileDialog.getSaveFileName(
            self,
            "Save Transcript",
            self.default_transcript_name(
                ".txt"
            ),
            "Text files (*.txt)",
        )

        if not filename:
            return

        try:

            with open(
                filename,
                "w",
                encoding="utf-8",
            ) as file:

                file.write(text)

            self.status_label.setText(
                f"Saved: {filename}"
            )

        except Exception as error:

            QMessageBox.critical(
                self,
                "Save Error",
                str(error),
            )

    def save_srt(self):

        if not self.current_segments:
            return

        filename, _ = QFileDialog.getSaveFileName(
            self,
            "Save SRT Subtitles",
            self.default_transcript_name(
                ".srt"
            ),
            "SubRip subtitles (*.srt)",
        )

        if not filename:
            return

        try:

            with open(
                filename,
                "w",
                encoding="utf-8",
            ) as file:

                counter = 1

                for segment in self.current_segments:

                    file.write(
                        f"{counter}\n"
                    )

                    file.write(
                        f"{format_srt_time(segment['start'])}"
                        f" --> "
                        f"{format_srt_time(segment['end'])}\n"
                    )

                    file.write(
                        segment["text"]
                        + "\n\n"
                    )

                    counter += 1

            self.status_label.setText(
                f"Saved SRT: {filename}"
            )

        except Exception as error:

            QMessageBox.critical(
                self,
                "Save Error",
                str(error),
            )

    def save_vtt(self):

        if not self.current_segments:
            return

        filename, _ = QFileDialog.getSaveFileName(
            self,
            "Save WebVTT Subtitles",
            self.default_transcript_name(
                ".vtt"
            ),
            "WebVTT subtitles (*.vtt)",
        )

        if not filename:
            return

        try:

            with open(
                filename,
                "w",
                encoding="utf-8",
            ) as file:

                file.write(
                    "WEBVTT\n\n"
                )

                for segment in self.current_segments:

                    file.write(
                        f"{format_vtt_time(segment['start'])}"
                        f" --> "
                        f"{format_vtt_time(segment['end'])}\n"
                    )

                    file.write(
                        segment["text"]
                        + "\n\n"
                    )

            self.status_label.setText(
                f"Saved VTT: {filename}"
            )

        except Exception as error:

            QMessageBox.critical(
                self,
                "Save Error",
                str(error),
            )

    def default_transcript_name(
        self,
        extension,
    ):

        if self.current_audio_file:

            stem = Path(
                self.current_audio_file
            ).stem

            return str(
                TRANSCRIPTS_DIR
                / f"{stem}{extension}"
            )

        timestamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S"
        )

        return str(
            TRANSCRIPTS_DIR
            / f"transcript_{timestamp}{extension}"
        )

    # ========================================================
    # HISTORY
    # ========================================================

    def load_history(self):

        if not HISTORY_FILE.exists():
            return []

        try:

            with open(
                HISTORY_FILE,
                "r",
                encoding="utf-8",
            ) as file:

                return json.load(file)

        except Exception:
            return []

    def save_history(
        self,
        results,
        model_name,
    ):

        for result in results:

            entry = {
                "audio_file": result["file"],
                "language": result["language"],
                "model": model_name,
                "created": datetime.now().isoformat(),
                "segments": result["segments"],
            }

            self.history.insert(
                0,
                entry,
            )

        self.history = self.history[:100]

        try:

            with open(
                HISTORY_FILE,
                "w",
                encoding="utf-8",
            ) as file:

                json.dump(
                    self.history,
                    file,
                    indent=2,
                    ensure_ascii=False,
                )

        except Exception as error:

            print(
                f"Could not save history: {error}"
            )

    def populate_history(self):

        self.history_list.clear()

        for entry in self.history:

            audio_file = Path(
                entry.get(
                    "audio_file",
                    "Unknown",
                )
            )

            item = QListWidgetItem(
                audio_file.name
            )

            item.setToolTip(
                str(audio_file)
            )

            item.setData(
                Qt.UserRole,
                entry,
            )

            self.history_list.addItem(
                item
            )

    def history_item_clicked(
        self,
        item,
    ):

        entry = item.data(
            Qt.UserRole
        )

        if not entry:
            return

        audio_file = entry.get(
            "audio_file"
        )

        if audio_file and Path(
            audio_file
        ).exists():

            self.set_audio_file(
                audio_file
            )

        self.current_segments = (
            entry.get(
                "segments",
                [],
            )
        )

        self.transcription_results = [
            {
                "file": audio_file,
                "language": entry.get(
                    "language",
                    "",
                ),
                "segments": self.current_segments,
            }
        ]

        self.display_segments(
            self.current_segments
        )

        language = entry.get(
            "language",
            "—",
        )

        self.language_label.setText(
            f"Language: {language}"
        )

        self.status_label.setText(
            "Loaded transcription from history."
        )

    def display_segments(
        self,
        segments,
    ):

        self.transcription_text.clear()

        for segment in segments:

            self.transcription_text.append(
                f"[{format_time(segment['start'])}"
                f" → "
                f"{format_time(segment['end'])}] "
                f"{segment['text']}"
            )

    # ========================================================
    # CONTEXT MENUS & FOLDER OPENING
    # ========================================================

    def open_recordings_folder(self):
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(RECORDINGS_DIR)))

    def open_containing_folder(self, path: str):
        try:
            parent = Path(path).parent
            if parent.exists():
                QDesktopServices.openUrl(QUrl.fromLocalFile(str(parent)))
        except Exception as e:
            QMessageBox.warning(self, "Open Folder", str(e))

    def file_context_menu(self, pos):
        # pos is in widget coordinates; map to global
        menu = QMenu(self)
        menu.setStyleSheet(
            "QMenu { background-color: #1b232c; color: #f2f4f6; border: 1px solid #3a4652; }"
            "QMenu::item { padding: 8px 16px; color: #f2f4f6; }"
            "QMenu::item:selected { background-color: #2d3b49; color: #ffffff; }"
        )

        open_action = QAction("Open Containing Folder", self)
        open_action.triggered.connect(lambda: self.open_containing_folder(self.current_audio_file) if self.current_audio_file else None)
        menu.addAction(open_action)

        if self.current_audio_file:
            send_action = QAction("Send to Local AI", self)
            send_action.triggered.connect(self.send_transcript_to_local_ai)
            menu.addAction(send_action)

            delete_action = QAction("Delete Audio File", self)
            delete_action.triggered.connect(self.delete_current_audio_file)
            menu.addAction(delete_action)

        if self.current_audio_file and self.current_audio_file.lower().endswith('.wav'):
            convert_action = QAction("Convert to MP3", self)
            convert_action.triggered.connect(self.convert_current_to_mp3)
            menu.addAction(convert_action)

        menu.exec(self.file_label.mapToGlobal(pos))

    def history_context_menu(self, pos):
        item = self.history_list.itemAt(pos)
        if not item:
            return

        entry = item.data(Qt.UserRole)
        audio_file = entry.get('audio_file')

        menu = QMenu(self)
        menu.setStyleSheet(
            "QMenu { background-color: #1b232c; color: #f2f4f6; border: 1px solid #3a4652; }"
            "QMenu::item { padding: 8px 16px; color: #f2f4f6; }"
            "QMenu::item:selected { background-color: #2d3b49; color: #ffffff; }"
        )

        open_action = QAction("Open Containing Folder", self)
        open_action.triggered.connect(lambda: self.open_containing_folder(audio_file))
        menu.addAction(open_action)

        if audio_file:
            delete_action = QAction("Delete Audio File", self)
            delete_action.triggered.connect(lambda: self.delete_audio_file(audio_file, from_history=True))
            menu.addAction(delete_action)

        if audio_file and str(audio_file).lower().endswith('.wav'):
            convert_action = QAction("Convert to MP3", self)
            convert_action.triggered.connect(lambda: self.convert_specific_wav_to_mp3(audio_file))
            menu.addAction(convert_action)

        menu.exec(self.history_list.mapToGlobal(pos))

    def delete_audio_file(self, path: str, from_history: bool = False):
        if not path:
            return

        file_path = Path(path)
        if not file_path.exists():
            QMessageBox.warning(self, "Delete Failed", "The audio file no longer exists.")
            return

        reply = QMessageBox.question(
            self,
            "Delete Audio File",
            f"Are you sure you want to permanently delete:\n\n{file_path}?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )

        if reply != QMessageBox.StandardButton.Yes:
            return

        try:
            file_path.unlink()

            if self.current_audio_file and Path(self.current_audio_file).resolve() == file_path.resolve():
                self.current_audio_file = None
                self.file_label.setText("No audio file selected.")
                self.metadata_label.setText("No audio loaded.")
                self.transcription_text.clear()
                self.waveform.set_audio(np.zeros(100), 0.0)
                self.player.stop()
                self.total_time_label.setText("00:00.00")
                self.current_time_label.setText("00:00.00")

            for index in range(self.history_list.count() - 1, -1, -1):
                item = self.history_list.item(index)
                entry = item.data(Qt.UserRole)
                if entry and entry.get("audio_file") == str(file_path):
                    self.history_list.takeItem(index)
                    break

            self.history = [
                entry for entry in self.history
                if entry.get("audio_file") != str(file_path)
            ]

            try:
                with open(HISTORY_FILE, "w", encoding="utf-8") as file:
                    json.dump(self.history, file, indent=2, ensure_ascii=False)
            except Exception:
                pass

            self.status_label.setText(f"Deleted: {file_path.name}")
            if from_history:
                self.populate_history()

        except Exception as error:
            QMessageBox.warning(self, "Delete Failed", str(error))

    def delete_current_audio_file(self):
        if not self.current_audio_file:
            QMessageBox.information(self, "No File", "No audio file is currently loaded.")
            return

        self.delete_audio_file(self.current_audio_file)

    def convert_specific_wav_to_mp3(self, path: str):
        try:
            mp3 = convert_wav_to_mp3(path)
            QMessageBox.information(self, "Converted", f"Saved MP3: {mp3}")
            self.populate_history()
        except Exception as e:
            QMessageBox.warning(self, "Conversion Failed", str(e))

    def convert_current_to_mp3(self):
        if not self.current_audio_file:
            QMessageBox.information(self, "No file", "No audio file is currently loaded.")
            return

        if not str(self.current_audio_file).lower().endswith('.wav'):
            QMessageBox.information(self, "Not a WAV", "Current file is not a WAV file.")
            return

        try:
            mp3 = convert_wav_to_mp3(self.current_audio_file)
            self.set_audio_file(mp3)
            QMessageBox.information(self, "Converted", f"Saved MP3: {mp3}")
        except Exception as e:
            QMessageBox.warning(self, "Conversion Failed", str(e))

    # ========================================================
    # CLOSE EVENT
    # ========================================================

    def closeEvent(self, event):

        if self.recording_thread:

            if self.recording_thread.isRunning():

                self.recording_thread.stop_recording()

                self.recording_thread.wait(
                    3000
                )

        if self.transcription_thread:

            if self.transcription_thread.isRunning():

                QMessageBox.warning(
                    self,
                    "Transcription Running",
                    "Please wait for the current "
                    "transcription to finish.",
                )

                event.ignore()

                return

        self.player.stop()

        event.accept()


# ============================================================
# APPLICATION ENTRY POINT
# ============================================================


def main():

    app = QApplication(
        sys.argv
    )

    app.setApplicationName(
        APP_NAME
    )

    app.setOrganizationName(
        "Chatter"
    )

    window = ChatterWindow()

    window.show()

    sys.exit(
        app.exec()
    )


if __name__ == "__main__":
    main()
