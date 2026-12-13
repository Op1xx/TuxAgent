"""Контроллер диалога настроек. Разметка — в ``ui/settings_dialog.ui``."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from PyQt6 import uic
from PyQt6.QtWidgets import QComboBox, QDialog, QFileDialog, QLineEdit, QWidget

from config import (
    DEVICES,
    DISTRO_CHOICES,
    DISTRO_MODES,
    LLM_BACKENDS,
    THEMES,
    UI_DIR,
    AppSettings,
    default_models_dir,
)
from distro import (
    FAMILY_LABELS,
    DistroDetectionError,
    DistroFamily,
    DistroInfo,
    detect_distro,
)
from hardware import check_devices
from llm import DEFAULT_CONTEXT, LLMError, find_llama_server


class SettingsDialog(QDialog):
    """Диалог настроек: дистрибутив, модель, пути и тема."""

    def __init__(self, settings: AppSettings, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._settings = settings
        self._detected: DistroInfo | None = None
        self._detection_error: str | None = None
        try:
            self._detected = detect_distro()
        except DistroDetectionError as error:
            self._detection_error = str(error)
        uic.loadUi(str(UI_DIR / "settings_dialog.ui"), self)
        self._fill_combos()
        self._load_values()
        self._connect_signals()

    def _fill_combos(self) -> None:
        for key, label in DISTRO_MODES.items():
            self.distroMode.addItem(label, key)
        for key, label in DISTRO_CHOICES.items():
            self.distroOverride.addItem(label, key)
        for key, label in LLM_BACKENDS.items():
            self.backendCombo.addItem(label, key)
        for key, label in THEMES.items():
            self.themeCombo.addItem(label, key)
        for key, label in DEVICES.items():
            self.deviceCombo.addItem(label, key)

    def _load_values(self) -> None:
        self._select(self.distroMode, self._settings.distro_mode)
        self._select(self.distroOverride, self._settings.distro_override or "debian")
        self._select(self.backendCombo, self._settings.llm_backend)
        self._select(self.themeCombo, self._settings.theme)
        self._select(self.deviceCombo, self._settings.device)
        self.modelPath.setText(self._settings.model_path)
        self.dataDir.setText(self._settings.data_dir)
        self.modelsDir.setText(self._settings.models_dir)
        self.warmupCheck.setChecked(self._settings.warmup)
        self.idleSpin.setValue(self._settings.idle_minutes)
        self._sync_enabled()

    @staticmethod
    def _select(combo: QComboBox, value: str) -> None:
        index = combo.findData(value)
        combo.setCurrentIndex(index if index >= 0 else 0)

    def _connect_signals(self) -> None:
        self.btnClose.clicked.connect(self.reject)
        self.cancelBtn.clicked.connect(self.reject)
        self.saveBtn.clicked.connect(self.accept)
        self.distroMode.currentIndexChanged.connect(self._sync_enabled)
        self.distroOverride.currentIndexChanged.connect(self._update_distro_hint)
        self.backendCombo.currentIndexChanged.connect(self._sync_enabled)
        self.modelPath.editingFinished.connect(self._update_device_hint)
        self.browseModelBtn.clicked.connect(self._browse_model)
        self.browseDataBtn.clicked.connect(lambda: self._browse_dir(self.dataDir))
        self.browseModelsBtn.clicked.connect(lambda: self._browse_dir(self.modelsDir))

    def _sync_enabled(self) -> None:
        manual = self.distroMode.currentData() == "manual"
        self.distroOverride.setEnabled(manual)
        self.distroOverrideLabel.setEnabled(manual)
        needs_file = self.backendCombo.currentData() == "llama_cpp"
        self.modelPath.setEnabled(needs_file)
        self.browseModelBtn.setEnabled(needs_file)
        self._update_distro_hint()
        self._update_device_hint()

    def _update_device_hint(self) -> None:
        """Показать, что влезает в память, и отключить недоступное устройство."""
        model = self.modelPath.text().strip()
        if self.backendCombo.currentData() != "llama_cpp":
            model = ""
        try:
            server = find_llama_server()
        except LLMError:
            server = None

        statuses = check_devices(model or None, DEFAULT_CONTEXT, server_path=server)
        by_key = {status.key: status for status in statuses}
        parts = [
            f"{DEVICES[status.key]}: {'доступно' if status.available else 'недоступно'} — "
            f"{status.reason}"
            for status in statuses
        ]
        text = ". ".join(parts) + "."
        self.deviceHint.setText(text)
        self.deviceHint.setToolTip(text)

        combo_model = self.deviceCombo.model()
        for index in range(self.deviceCombo.count()):
            key = str(self.deviceCombo.itemData(index))
            status = by_key.get(key)
            item = combo_model.item(index) if hasattr(combo_model, "item") else None
            if item is not None:
                item.setEnabled(status is None or status.available)

        current = str(self.deviceCombo.currentData())
        if current in by_key and not by_key[current].available:
            self._select(self.deviceCombo, "auto")

    def _update_distro_hint(self) -> None:
        """Показать реальную систему и предупредить о ручном расхождении."""
        if self._detected is None:
            detail = self._detection_error or "неизвестная ошибка"
            self.distroHint.setText(f"Не удалось определить систему: {detail}")
            self.distroHint.setToolTip(detail)
            return

        detected = self._detected
        parts = [
            f"Система: {detected.display_name}",
            f"семейство: {FAMILY_LABELS[detected.family]}",
        ]
        if detected.version_id:
            parts.append(f"версия: {detected.version_id}")
        text = " · ".join(parts) + "."

        if self.distroMode.currentData() == "manual":
            try:
                selected = DistroFamily(str(self.distroOverride.currentData()))
            except ValueError:
                selected = DistroFamily.UNKNOWN
            if selected is not detected.family:
                text += (
                    f" Выбран профиль «{FAMILY_LABELS[selected]}», он не совпадает "
                    "с реальной системой: команды пакетного менеджера могут не подойти."
                )
            else:
                text += " Выбранный профиль совпадает с реальной системой."
        else:
            text += " Режим «Авто»: семейство определяется по /etc/os-release."

        self.distroHint.setText(text)
        self.distroHint.setToolTip(text)

    def _browse_model(self) -> None:
        start = self.modelPath.text().strip()
        if not start:
            start = str(Path(self._settings.models_dir).expanduser())
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Выбрать модель",
            start,
            "GGUF (*.gguf);;Все файлы (*)",
        )
        if path:
            self.modelPath.setText(path)

    def _browse_dir(self, field: QLineEdit) -> None:
        start = field.text().strip()
        if not start:
            start = str(Path(self._settings.models_dir).expanduser())
        path = QFileDialog.getExistingDirectory(self, "Выбрать каталог", start)
        if path:
            field.setText(path)

    def result_settings(self) -> AppSettings:
        """Настройки, введённые пользователем."""
        manual = self.distroMode.currentData() == "manual"
        return replace(
            self._settings,
            distro_mode=self.distroMode.currentData(),
            distro_override=self.distroOverride.currentData() if manual else "",
            llm_backend=self.backendCombo.currentData(),
            model_path=self.modelPath.text().strip(),
            data_dir=self.dataDir.text().strip() or self._settings.data_dir,
            models_dir=self.modelsDir.text().strip() or str(default_models_dir()),
            theme=self.themeCombo.currentData(),
            warmup=self.warmupCheck.isChecked(),
            device=self.deviceCombo.currentData(),
            idle_minutes=self.idleSpin.value(),
        )
