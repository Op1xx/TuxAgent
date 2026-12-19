"""Контроллер главного окна. Разметка хранится в ``ui/main_window.ui``."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from PyQt6 import uic
from PyQt6.QtCore import QEvent, QObject, QPoint, QRect, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QCloseEvent, QContextMenuEvent, QKeyEvent, QMouseEvent, QResizeEvent
from PyQt6.QtWidgets import (
    QApplication,
    QDialog,
    QFrame,
    QLabel,
    QMenu,
    QMessageBox,
    QTextEdit,
    QWidget,
)

from agent import Agent, AgentEvent, AgentTurn
from agent_worker import AgentTask
from audit import AuditLogger
from chat_store import ChatMessage, ChatSession, ChatStore, format_chat_time, utc_now_iso
from config import UI_DIR, AppSettings, ensure_runtime_dirs, load_settings, save_settings
from confirm_dialog import ConfirmDialog
from distro import DistroDetectionError, detect_distro, resolve_distro
from llm import LLMBackend, LLMError, create_backend
from package_managers import PackageManagerError, create_package_manager_for_settings
from safety import PathPolicy
from settings_dialog import SettingsDialog
from tools import ToolRegistry, default_tools

logger = logging.getLogger(__name__)

TASK_MARKERS = {
    "pending": "○",
    "running": "●",
    "done": "✓",
    "error": "×",
}
PANEL_BREAKPOINT = 1080
AUTO_CHAT_NAME_LIMIT = 40
# Стартовые ширины боковых колонок в QSplitter и зона захвата края окна.
TASKS_PANEL_WIDTH = 280
SIDEBAR_WIDTH = 292
RESIZE_MARGIN = 6
RESIZE_CURSORS = {
    Qt.Edge.LeftEdge: Qt.CursorShape.SizeHorCursor,
    Qt.Edge.RightEdge: Qt.CursorShape.SizeHorCursor,
    Qt.Edge.TopEdge: Qt.CursorShape.SizeVerCursor,
    Qt.Edge.BottomEdge: Qt.CursorShape.SizeVerCursor,
    Qt.Edge.LeftEdge | Qt.Edge.TopEdge: Qt.CursorShape.SizeFDiagCursor,
    Qt.Edge.RightEdge | Qt.Edge.TopEdge: Qt.CursorShape.SizeBDiagCursor,
    Qt.Edge.LeftEdge | Qt.Edge.BottomEdge: Qt.CursorShape.SizeBDiagCursor,
    Qt.Edge.RightEdge | Qt.Edge.BottomEdge: Qt.CursorShape.SizeFDiagCursor,
}


def build_agent(settings: AppSettings, backend: LLMBackend | None = None) -> Agent:
    """Собрать агента под текущие настройки.

    Пакетный менеджер может отсутствовать: тогда агент работает с файловыми
    инструментами, а изменяющие пакетные операции блокируются. При ручном
    профиле дистрибутива, не совпадающем с системой, изменяющие пакетные
    операции тоже блокируются (правило из ``AGENTS.md``).
    """
    manager = None
    warning: str | None = None
    distro_name = "Linux"
    try:
        detected = detect_distro()
        distro_name = detected.display_name
        resolution = resolve_distro(
            detected,
            settings.distro_mode,
            settings.distro_override or None,
        )
        warning = resolution.warning
        selection = create_package_manager_for_settings(
            detected,
            settings.distro_mode,
            settings.distro_override or None,
        )
        manager = selection.manager
        warning = warning or selection.warning
    except DistroDetectionError as error:
        logger.warning("Не удалось определить дистрибутив: %s", error)
        warning = str(error)
    except PackageManagerError as error:
        logger.warning("Пакетный менеджер недоступен: %s", error)

    if manager is not None:
        distro_name = f"{distro_name} ({manager.name})"

    policy = PathPolicy()
    audit = AuditLogger(settings.data_dir)
    registry = ToolRegistry(default_tools(policy=policy, manager=manager, audit=audit))
    backend = backend or create_backend(
        settings.llm_backend,
        model_path=settings.model_path,
        models_dir=settings.models_dir,
        distro_name=distro_name,
        data_dir=settings.data_dir,
        device=settings.device,
    )
    return Agent(backend, registry, package_ops_allowed=warning is None)


@dataclass(slots=True)
class TaskItem:
    """Один пункт плана, который показывает агент."""

    title: str
    status: str = "pending"
    detail: str = ""


class MainWindow(QWidget):
    """Главное окно: чаты, ввод запроса, задачи, статус и настройки."""

    settings_changed = pyqtSignal(object)
    # Подсказки из рабочего потока (загрузка модели, токены ответа) — через сигнал.
    status_hint = pyqtSignal(str)
    token_hint = pyqtSignal(str)

    def __init__(
        self,
        settings: AppSettings | None = None,
        parent: QWidget | None = None,
        *,
        agent_factory: Callable[..., Agent] | None = None,
    ) -> None:
        super().__init__(parent)
        self._settings = settings or load_settings()
        uic.loadUi(str(UI_DIR / "main_window.ui"), self)
        # Своя шапка topbar вместо системного заголовка: иначе два «×».
        self.setWindowFlag(Qt.WindowType.FramelessWindowHint, True)
        # Колонки тянутся мышью; лишнее место всегда уходит центральной панели.
        self.bodySplitter.setStretchFactor(0, 0)
        self.bodySplitter.setStretchFactor(1, 1)
        self.bodySplitter.setStretchFactor(2, 0)
        self.bodySplitter.setSizes([TASKS_PANEL_WIDTH, 700, SIDEBAR_WIDTH])
        # Mouse tracking нужен, чтобы курсор на краю окна менялся без нажатия:
        # дочерние виджеты игнорируют движение и оно доходит до окна.
        self.setMouseTracking(True)
        for widget in self.findChildren(QWidget):
            widget.setMouseTracking(True)
        QApplication.instance().installEventFilter(self)
        self._resize_edge = Qt.Edge(0)
        self._resize_origin = QPoint()
        self._resize_start = QRect()
        self._store = ChatStore(self._settings.data_dir)
        self._chats = self._store.load()
        self._active_chat_id: str | None = None
        self._chat_items: list[QFrame] = []
        self._task_widgets: list[QFrame] = []
        self._agent_factory = agent_factory or build_agent
        self._agent: Agent | None = None
        self._backend: LLMBackend | None = None
        self._backend_key: tuple[str, str, str] | None = None
        self._warmup: AgentTask | None = None
        self._task: AgentTask | None = None
        self._last_activity = time.monotonic()
        self._stream_label: QLabel | None = None
        self._chat_tasks: dict[str, list[TaskItem]] = {}
        self._task_base: dict[str, int] = {}
        self._idle_timer = QTimer(self)
        self._idle_timer.setInterval(30_000)
        self._idle_timer.timeout.connect(self._maybe_unload_model)
        self._idle_timer.start()
        self._connect_signals()
        self.status_hint.connect(lambda text: self.set_status("thinking", text))
        self.token_hint.connect(self._on_token)
        self._update_panel_buttons()
        self.set_status("idle", "Ожидание запроса")
        self._restore_chats()
        QTimer.singleShot(0, self._warm_up)

    def _connect_signals(self) -> None:
        self.promptSend.clicked.connect(lambda: self._submit(self.promptInput))
        self.followupSend.clicked.connect(lambda: self._submit(self.followupInput))
        self.promptInput.installEventFilter(self)
        self.followupInput.installEventFilter(self)
        self.topbar.installEventFilter(self)
        self.btnMin.clicked.connect(self.showMinimized)
        self.btnMax.clicked.connect(self._toggle_maximized)
        self.btnClose.clicked.connect(self.close)
        self.menuBtn.clicked.connect(self._toggle_sidebar)
        self.tasksBtn.clicked.connect(self._toggle_tasks)
        self.stopBtn.clicked.connect(self._stop_request)
        self.settingsBtn.clicked.connect(self.open_settings)
        self.newChatBtn.clicked.connect(self._new_chat)

    def _toggle_maximized(self) -> None:
        if self.isMaximized():
            self.showNormal()
        else:
            self.showMaximized()

    def _toggle_sidebar(self) -> None:
        show = not self.sidebar.isVisible()
        if show and self.tasksPanel.isVisible() and self.width() < PANEL_BREAKPOINT:
            self.tasksPanel.setVisible(False)
        self.sidebar.setVisible(show)
        self._update_panel_buttons()

    def _toggle_tasks(self) -> None:
        show = not self.tasksPanel.isVisible()
        if show and self.sidebar.isVisible() and self.width() < PANEL_BREAKPOINT:
            self.sidebar.setVisible(False)
        self.tasksPanel.setVisible(show)
        self._update_panel_buttons()

    def _update_panel_buttons(self) -> None:
        for button, visible in (
            (self.tasksBtn, self.tasksPanel.isVisible()),
            (self.menuBtn, self.sidebar.isVisible()),
        ):
            button.setProperty("active", visible)
            self._repolish(button)

    def _resize_filter(self, watched: QObject, event: QEvent) -> bool:
        """Края окна ловим раньше дочерних виджетов: они иначе съедают нажатие."""
        if (
            not isinstance(watched, QWidget)
            or watched.window() is not self
            or not isinstance(event, QMouseEvent)
            or self.isMaximized()
        ):
            return False
        pos = watched.mapTo(self, event.position().toPoint())
        if event.type() == QEvent.Type.MouseButtonPress:
            if event.button() != Qt.MouseButton.LeftButton:
                return False
            edges = self._resize_edges(pos)
            if not edges:
                return False
            self._start_resize(edges, event)
            return True
        if event.type() == QEvent.Type.MouseMove:
            if not event.buttons():
                self._resize_edge = Qt.Edge(0)
            elif self._resize_edge:
                # Композитор не взял resize — тянем сами.
                self._apply_resize(event.globalPosition().toPoint())
                return True
            cursor = RESIZE_CURSORS.get(self._resize_edges(pos), Qt.CursorShape.ArrowCursor)
            if self.cursor().shape() != cursor:
                self.setCursor(cursor)
        elif event.type() == QEvent.Type.MouseButtonRelease:
            self._resize_edge = Qt.Edge(0)
        return False

    def _start_resize(self, edges: Qt.Edge, event: QMouseEvent) -> None:
        """Попросить композитор/WM тянуть край; если не взял — тянем вручную."""
        self._resize_edge = edges
        self._resize_origin = event.globalPosition().toPoint()
        self._resize_start = self.geometry()
        handle = self.windowHandle()
        if handle is not None:
            handle.startSystemResize(edges)

    def _apply_resize(self, pos: QPoint) -> None:
        """Запасной ручной resize: двигаем ширину/высоту сами."""
        delta = pos - self._resize_origin
        geometry = QRect(self._resize_start)
        if self._resize_edge & Qt.Edge.LeftEdge:
            geometry.setLeft(geometry.left() + delta.x())
        if self._resize_edge & Qt.Edge.RightEdge:
            geometry.setRight(geometry.right() + delta.x())
        if self._resize_edge & Qt.Edge.TopEdge:
            geometry.setTop(geometry.top() + delta.y())
        if self._resize_edge & Qt.Edge.BottomEdge:
            geometry.setBottom(geometry.bottom() + delta.y())
        self.setGeometry(geometry.normalized())

    def _resize_edges(self, pos: QPoint) -> Qt.Edge:
        """Какой край/угол окна под курсором."""
        edges = Qt.Edge(0)
        if pos.x() <= RESIZE_MARGIN:
            edges |= Qt.Edge.LeftEdge
        elif pos.x() >= self.width() - RESIZE_MARGIN:
            edges |= Qt.Edge.RightEdge
        if pos.y() <= RESIZE_MARGIN:
            edges |= Qt.Edge.TopEdge
        elif pos.y() >= self.height() - RESIZE_MARGIN:
            edges |= Qt.Edge.BottomEdge
        return edges

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        if (
            self.width() < PANEL_BREAKPOINT
            and self.tasksPanel.isVisible()
            and self.sidebar.isVisible()
        ):
            self.tasksPanel.setVisible(False)
            self._update_panel_buttons()

    def closeEvent(self, event: QCloseEvent) -> None:
        """Отменить цикл и дождаться текущей фазы перед выходом."""
        agent = self._agent
        if agent is not None:
            agent.cancel()
        task = self._task
        if task is not None and task.isRunning() and not task.wait(5000):
            # Фаза не успела завершиться: не даём Qt уничтожить работающий поток.
            task.terminate()
            task.wait(1000)
        warmup = self._warmup
        if warmup is not None and warmup.isRunning() and not warmup.wait(3000):
            warmup.terminate()
            warmup.wait(1000)
        self._close_backend()
        super().closeEvent(event)

    def _backend_signature(self) -> tuple[str, str, str]:
        """Параметры, при смене которых llama-server нужно перезапустить."""
        return (self._settings.llm_backend, self._settings.model_path, self._settings.models_dir)

    def _attach_status_hint(self, backend: LLMBackend) -> None:
        """Показать «Загружаю модель…» и стримить ответ из рабочего потока."""
        if hasattr(backend, "on_status"):
            backend.on_status = self.status_hint.emit  # type: ignore[attr-defined]
        if hasattr(backend, "on_token"):
            backend.on_token = self.token_hint.emit  # type: ignore[attr-defined]

    def _on_token(self, text: str) -> None:
        """Дописать текст ответа в текущее сообщение по мере генерации."""
        if not text:
            return
        if self._stream_label is None:
            label = QLabel("", self.transcriptContent)
            label.setProperty("kind", "answer")
            label.setWordWrap(True)
            label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            layout = self.transcriptLayout
            layout.insertWidget(max(0, layout.count() - 1), label)
            self._stream_label = label
        self._stream_label.setText(self._stream_label.text() + text)
        self._scroll_transcript_to_bottom()

    def _stop_request(self) -> None:
        """Прервать текущий запрос: цикл и поток llama-server."""
        agent = self._agent
        backend = self._backend
        if agent is None and backend is None:
            return
        if agent is not None:
            agent.cancel()
        if backend is not None and hasattr(backend, "abort"):
            backend.abort()  # type: ignore[attr-defined]
        self.set_status("thinking", "Останавливаю…")

    def _prepare_backend(self) -> None:
        """Закрыть старый бэкенд, если сменились бэкенд или модель."""
        if self._backend_signature() != self._backend_key:
            self._close_backend()

    def _warm_up(self) -> None:
        """Загрузить модель и прогреть кэш промпта в фоне, если включено."""
        if not self._settings.warmup:
            return
        self._prepare_backend()
        try:
            agent = self._agent_factory(self._settings, self._backend)
        except (LLMError, PackageManagerError) as error:
            logger.warning("Прогрев модели недоступен: %s", error)
            return
        self._backend = agent.backend
        self._backend_key = self._backend_signature()
        self._attach_status_hint(agent.backend)
        warmup = getattr(agent.backend, "warmup", None)
        if not callable(warmup):
            return
        self._warmup = AgentTask(lambda: warmup(agent.registry.schemas()), self)
        self._warmup.finished_turn.connect(self._on_warmup_done)
        self._warmup.failed.connect(self._on_warmup_failed)
        self.set_status("thinking", "Загружаю модель…")
        self._warmup.start()

    def _on_warmup_done(self, _result: object) -> None:
        logger.info("Модель прогрета")
        if not self._request_running():
            self.set_status("idle", "Ожидание запроса")

    def _on_warmup_failed(self, message: str) -> None:
        logger.warning("Прогрев модели не удался: %s", message)
        if not self._request_running():
            self.set_status("error", "Модель не прогрелась")

    def _request_running(self) -> bool:
        return self._task is not None and self._task.isRunning()

    def _warmup_running(self) -> bool:
        return self._warmup is not None and self._warmup.isRunning()

    def _maybe_unload_model(self) -> None:
        """Выгрузить модель после простоя: на 8 ГБ RAM llama-server держит ~4.5 ГБ."""
        minutes = self._settings.idle_minutes
        if minutes <= 0 or self._backend is None:
            return
        if self._request_running() or self._warmup_running():
            return
        if time.monotonic() - self._last_activity < minutes * 60:
            return
        logger.info("Выгружаю модель после %s мин простоя", minutes)
        self._close_backend()
        self.set_status("idle", "Модель выгружена — загрузится при следующем запросе")

    def _close_backend(self) -> None:
        """Остановить llama-server, если он поднят этим окном."""
        backend = self._backend
        self._backend = None
        self._backend_key = None
        close = getattr(backend, "close", None)
        if callable(close):
            close()

    def set_status(self, state: str, text: str) -> None:
        """Обновить статус: idle, thinking, running, waiting, error, done."""
        self.statusText.setText(text)
        for widget in (self.statusDot, self.statusText):
            widget.setProperty("state", state)
            self._repolish(widget)

    @staticmethod
    def _repolish(widget: QWidget) -> None:
        style = widget.style()
        style.unpolish(widget)
        style.polish(widget)

    def _flash_status(self, text: str, delay: int = 2000) -> None:
        """Показать сообщение и вернуть статус в idle, если окно ещё живо.

        Таймер привязан к окну, поэтому при закрытии он уничтожается вместе с
        ним и не пытается обратиться к удалённым виджетам.
        """
        self.set_status("done", text)
        timer = QTimer(self)
        timer.setSingleShot(True)
        timer.timeout.connect(lambda: self.set_status("idle", "Ожидание запроса"))
        timer.start(delay)

    def set_task_context(self, chat_name: str, context: str) -> None:
        """Показать имя чата и контекст текущей задачи."""
        self.tasksChat.setText(chat_name)
        self.tasksContext.setText(context or "Контекст запроса появится здесь.")

    def set_tasks(self, tasks: Sequence[TaskItem]) -> None:
        """Обновить план задач, который показывает панель слева."""
        for widget in self._task_widgets:
            self.tasksListLayout.removeWidget(widget)
            widget.hide()
            widget.deleteLater()
        self._task_widgets.clear()
        self.tasksEmpty.setVisible(not tasks)

        for task in tasks:
            item = uic.loadUi(str(UI_DIR / "task_item.ui"))
            item.setProperty("status", task.status)
            item.taskMarker.setText(TASK_MARKERS.get(task.status, "○"))
            item.taskTitle.setText(task.title)
            item.taskDetail.setText(task.detail)
            item.taskDetail.setVisible(bool(task.detail))
            self._repolish(item)
            self.tasksListLayout.insertWidget(
                max(0, self.tasksListLayout.count() - 1),
                item,
            )
            self._task_widgets.append(item)

        if tasks:
            if self.sidebar.isVisible() and self.width() < PANEL_BREAKPOINT:
                self.sidebar.setVisible(False)
            self.tasksPanel.setVisible(True)
        self._update_panel_buttons()

    def _active_chat(self) -> ChatSession | None:
        for chat in self._chats:
            if chat.id == self._active_chat_id:
                return chat
        return None

    def _chat_by_id(self, chat_id: str) -> ChatSession | None:
        for chat in self._chats:
            if chat.id == chat_id:
                return chat
        return None

    def _create_chat(self) -> ChatSession:
        chat = ChatSession(name="Новый чат")
        self._chats.insert(0, chat)
        self._active_chat_id = chat.id
        return chat

    def _new_chat(self) -> None:
        """Создать новый чат и открыть его."""
        chat = self._create_chat()
        self._save_chats()
        self._rebuild_chat_list()
        self._activate_chat(chat.id)
        self.promptInput.setFocus()

    def _restore_chats(self) -> None:
        if not self._chats:
            self._clear_transcript()
            self.stack.setCurrentIndex(0)
            self.set_task_context("Новый чат", "")
            return
        self._chats.sort(key=lambda chat: chat.updated_at, reverse=True)
        self._rebuild_chat_list()
        self._activate_chat(self._chats[0].id)

    def _rebuild_chat_list(self) -> None:
        for item in self._chat_items:
            self.chatListLayout.removeWidget(item)
            item.hide()
            item.deleteLater()
        self._chat_items.clear()

        for chat in self._chats:
            item = uic.loadUi(str(UI_DIR / "chat_item.ui"))
            active = chat.id == self._active_chat_id
            item.setProperty("chatId", chat.id)
            item.setProperty("active", active)
            item.chatName.setText(chat.name)
            item.chatName.setToolTip(chat.name)
            item.chatTime.setText(format_chat_time(chat.updated_at))
            item.chatDot.setVisible(active)
            item.chatDelete.clicked.connect(
                lambda _checked=False, chat_id=chat.id: self._delete_chat(chat_id)
            )
            item.installEventFilter(self)
            for child in item.findChildren(QLabel):
                child.installEventFilter(self)
            self._repolish(item)
            self.chatListLayout.insertWidget(
                max(0, self.chatListLayout.count() - 1),
                item,
            )
            self._chat_items.append(item)

    @staticmethod
    def _chat_frame_for(watched: QObject) -> QFrame | None:
        current: QObject | None = watched
        while current is not None:
            if isinstance(current, QFrame) and current.property("chatId"):
                return current
            current = current.parent()
        return None

    def _delete_chat(self, chat_id: str) -> None:
        """Спросить подтверждение и удалить чат."""
        chat = self._chat_by_id(chat_id)
        if chat is None:
            return
        box = QMessageBox(self)
        box.setWindowTitle("Удалить чат")
        box.setIcon(QMessageBox.Icon.Warning)
        box.setText(f"Удалить чат «{chat.name}»?\nИсторию сообщений восстановить нельзя.")
        delete_button = box.addButton("Удалить", QMessageBox.ButtonRole.DestructiveRole)
        box.addButton("Отмена", QMessageBox.ButtonRole.RejectRole)
        box.exec()
        if box.clickedButton() is delete_button:
            self._remove_chat(chat_id)

    def _remove_chat(self, chat_id: str) -> None:
        """Удалить чат без подтверждения; после последнего колонка закрывается."""
        chat = self._chat_by_id(chat_id)
        if chat is None:
            return
        index = self._chats.index(chat)
        was_active = chat.id == self._active_chat_id
        self._chats.pop(index)
        self._chat_tasks.pop(chat_id, None)
        self._task_base.pop(chat_id, None)

        if not self._chats:
            self._active_chat_id = None
            saved = self._save_chats()
            self._rebuild_chat_list()
            self._clear_transcript()
            self.stack.setCurrentIndex(0)
            self.set_tasks([])
            self.set_task_context("Новый чат", "")
            self.sidebar.setVisible(False)
            self._update_panel_buttons()
            if saved:
                self._flash_status("Чат удалён")
            return

        if was_active:
            self._active_chat_id = self._chats[min(index, len(self._chats) - 1)].id

        saved = self._save_chats()
        self._rebuild_chat_list()
        active = self._active_chat()
        if active is not None:
            self._render_transcript(active)
            self.stack.setCurrentIndex(1 if active.messages else 0)
            self.set_task_context(active.name, self._task_preview(active))
        if saved:
            self._flash_status("Чат удалён")

    def _show_chat_menu(self, chat_id: str, global_pos: QPoint) -> None:
        menu = QMenu(self)
        delete_action = menu.addAction("Удалить чат")
        if menu.exec(global_pos) == delete_action:
            self._delete_chat(chat_id)

    def _activate_chat(self, chat_id: str) -> None:
        self._active_chat_id = chat_id
        self._rebuild_chat_list()
        chat = self._chat_by_id(chat_id)
        if chat is None:
            self._clear_transcript()
            self.stack.setCurrentIndex(0)
            self.set_task_context("Новый чат", "")
            return
        self._render_transcript(chat)
        self.stack.setCurrentIndex(1 if chat.messages else 0)
        self.set_task_context(chat.name, self._task_preview(chat))
        self.set_tasks(self._chat_tasks.get(chat_id, []))

    @staticmethod
    def _task_preview(chat: ChatSession) -> str:
        for message in reversed(chat.messages):
            if message.kind == "command":
                text = message.text.removeprefix("› ").strip()
                return text if len(text) <= 160 else f"{text[:157].rstrip()}…"
        return ""

    def _render_transcript(self, chat: ChatSession) -> None:
        self._clear_transcript()
        for message in chat.messages:
            self._append_message(message.kind, message.text)

    def _clear_transcript(self) -> None:
        layout = self.transcriptLayout
        while layout.count() > 1:
            item = layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

    def _save_chats(self) -> bool:
        try:
            self._store.save(self._chats)
        except OSError as error:
            logger.warning("Не удалось сохранить чаты: %s", error)
            self.set_status("error", f"Не удалось сохранить чаты: {error}")
            return False
        return True

    def _submit(self, field: QTextEdit) -> None:
        text = field.toPlainText().strip()
        if not text:
            return
        field.clear()

        chat = self._active_chat()
        if chat is None:
            chat = self._create_chat()
            self._rebuild_chat_list()

        # ЗАГЛУШКА: пока имя чата — первые 40 символов запроса.
        # На этапе агентного цикла LLM будет сама придумывать короткое название.
        if not chat.auto_named:
            clean = " ".join(text.split())
            truncated = clean[:AUTO_CHAT_NAME_LIMIT]
            chat.name = truncated + ("…" if len(clean) > AUTO_CHAT_NAME_LIMIT else "")
            chat.auto_named = True

        chat.updated_at = utc_now_iso()
        self._chats.remove(chat)
        self._chats.insert(0, chat)
        command = ChatMessage(kind="command", text=f"› {text}")
        chat.messages.append(command)
        saved = self._save_chats()
        self._rebuild_chat_list()

        self.stack.setCurrentIndex(1)
        self.set_task_context(chat.name, self._task_preview(chat))
        self._append_message(command.kind, command.text)
        if saved:
            self.set_status("thinking", "Думаю…")
        self._start_agent(chat.id, text)

    def _chat_history(self, chat_id: str) -> list[tuple[str, str]]:
        """Прошлые реплики чата для модели: команды пользователя и ответы агента.

        Последнее сообщение — только что добавленная команда, её агент получает
        отдельно как ``request``.
        """
        chat = self._chat_by_id(chat_id)
        if chat is None:
            return []
        pairs: list[tuple[str, str]] = []
        for message in chat.messages[:-1]:
            if message.kind == "command":
                pairs.append(("user", message.text.removeprefix("› ")))
            elif message.kind == "answer":
                pairs.append(("assistant", message.text))
        return pairs

    def _start_agent(self, chat_id: str, request: str) -> None:
        """Собрать агента и запустить первую фазу запроса."""
        self._task_base[chat_id] = len(self._chat_tasks.get(chat_id, []))
        self._prepare_backend()
        try:
            agent = self._agent_factory(self._settings, self._backend)
        except (LLMError, PackageManagerError) as error:
            self._append_agent_message(chat_id, "info", f"Агент недоступен: {error}")
            self.set_status("error", "Агент недоступен")
            self._save_chats()
            return
        self._backend = agent.backend
        self._backend_key = self._backend_signature()
        self._attach_status_hint(agent.backend)
        self._agent = agent
        self._set_busy(True)
        self._last_activity = time.monotonic()
        self.set_status("thinking", "Думаю…")
        history = self._chat_history(chat_id)
        self._run_phase(chat_id, lambda: agent.start(request, history))

    def _run_phase(self, chat_id: str, work: Callable[[], AgentTurn]) -> None:
        """Выполнить одну фазу цикла в фоне, не блокируя окно."""
        task = AgentTask(work, self)
        task.finished_turn.connect(lambda turn: self._on_turn(chat_id, turn))
        task.failed.connect(lambda message: self._on_agent_failure(chat_id, message))
        task.finished.connect(lambda: self._on_task_finished(task))
        self._task = task
        task.start()

    def _on_task_finished(self, task: AgentTask) -> None:
        if self._task is task:
            self._task = None
        task.deleteLater()

    def _on_turn(self, chat_id: str, turn: AgentTurn) -> None:
        """Применить события хода и либо спросить подтверждение, либо закончить."""
        self._last_activity = time.monotonic()
        for event in turn.events:
            self._apply_event(chat_id, event)
        self._save_chats()
        self._rebuild_chat_list()

        if turn.pending is not None:
            self.set_status("waiting", "Жду подтверждения")
            allowed = ConfirmDialog.ask(turn.pending, self)
            agent = self._agent
            if agent is None:
                self._set_busy(False)
                return
            self.set_status("thinking", "Продолжаю…")
            self._run_phase(chat_id, lambda: agent.resume(allowed))
            return

        self._set_busy(False)
        self._agent = None
        self._stream_label = None

    def _on_agent_failure(self, chat_id: str, message: str) -> None:
        logger.warning("Агентный цикл завершился ошибкой: %s", message)
        self._last_activity = time.monotonic()
        self._stream_label = None
        self._append_agent_message(chat_id, "info", f"Ошибка агента: {message}")
        self.set_status("error", "Ошибка агента")
        self._set_busy(False)
        self._save_chats()
        self._agent = None

    def _apply_event(self, chat_id: str, event: AgentEvent) -> None:
        if event.kind == "status":
            self.set_status(event.state, event.text)
        elif event.kind == "message":
            streamed = self._stream_label is not None and event.message_kind == "answer"
            if streamed and self._stream_label is not None:
                self._stream_label.setText(event.text)
                self._stream_label = None
            self._append_agent_message(
                chat_id, event.message_kind, event.text, display=not streamed
            )
        elif event.kind == "tasks":
            current = [TaskItem(step.title, step.status, step.detail) for step in event.tasks]
            base = self._task_base.get(chat_id, 0)
            previous = self._chat_tasks.get(chat_id, [])[:base]
            merged = previous + current
            self._chat_tasks[chat_id] = merged
            self.set_tasks(merged)

    def _append_agent_message(
        self, chat_id: str, kind: str, text: str, *, display: bool = True
    ) -> None:
        """Добавить сообщение агента в историю и, если чат активен, в ленту."""
        if not text:
            return
        chat = self._chat_by_id(chat_id)
        if chat is None:
            return
        chat.messages.append(ChatMessage(kind=kind, text=text))
        chat.updated_at = utc_now_iso()
        if display and chat.id == self._active_chat_id:
            self._append_message(kind, text)

    def _set_busy(self, busy: bool) -> None:
        """Заблокировать ввод, пока цикл выполняется."""
        for widget in (
            self.promptInput,
            self.followupInput,
            self.promptSend,
            self.followupSend,
        ):
            widget.setEnabled(not busy)
        self.stopBtn.setEnabled(busy)

    def _append_message(self, kind: str, text: str) -> None:
        label = QLabel(text, self.transcriptContent)
        label.setProperty("kind", kind)
        label.setWordWrap(True)
        label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout = self.transcriptLayout
        layout.insertWidget(max(0, layout.count() - 1), label)
        QTimer.singleShot(0, self._scroll_transcript_to_bottom)

    def _scroll_transcript_to_bottom(self) -> None:
        try:
            bar = self.transcript.verticalScrollBar()
            bar.setValue(bar.maximum())
        except RuntimeError:
            # Окно уже закрыто, прокручивать нечего.
            return

    def reset_session(self) -> None:
        """Очистить сообщения активного чата и вернуться на стартовый экран."""
        if self._agent is not None:
            self._agent.cancel()
        self._set_busy(False)
        chat = self._active_chat()
        saved = True
        if chat is not None:
            chat.messages.clear()
            chat.updated_at = utc_now_iso()
            saved = self._save_chats()
            self._rebuild_chat_list()
        self._clear_transcript()
        self.promptInput.clear()
        self.followupInput.clear()
        self.stack.setCurrentIndex(0)
        if chat is not None:
            self._chat_tasks.pop(chat.id, None)
            self._task_base.pop(chat.id, None)
        self.set_tasks([])
        self.set_task_context(chat.name if chat is not None else "Новый чат", "")
        if saved:
            self.set_status("idle", "Ожидание запроса")

    def open_settings(self) -> None:
        """Открыть диалог настроек и сохранить изменения."""
        dialog = SettingsDialog(self._settings, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            new_settings = dialog.result_settings()
            try:
                ensure_runtime_dirs(new_settings)
            except OSError as error:
                self.set_status("error", f"Не удалось создать каталог: {error}")
                return
            old_data_dir = self._settings.data_dir
            self._settings = new_settings
            save_settings(self._settings)
            saved = True
            if new_settings.data_dir != old_data_dir:
                self._store = ChatStore(new_settings.data_dir)
                saved = self._save_chats()
            self.settings_changed.emit(self._settings)
            warning = self._distro_warning()
            if warning:
                logger.warning("Профиль дистрибутива не совпадает с системой: %s", warning)
                QMessageBox.warning(self, "Профиль дистрибутива", warning)
            if saved:
                self._flash_status("Настройки сохранены", 2500)

    def _distro_warning(self) -> str | None:
        """Предупреждение, если ручной профиль не совпадает с системой."""
        try:
            detected = detect_distro()
        except DistroDetectionError as error:
            return str(error)
        return resolve_distro(
            detected,
            self._settings.distro_mode,
            self._settings.distro_override,
        ).warning

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if self._resize_filter(watched, event):
            return True
        if watched in (self.promptInput, self.followupInput):
            if event.type() == QEvent.Type.KeyPress:
                key_event = event
                if isinstance(key_event, QKeyEvent):
                    enter = key_event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
                    shift = bool(key_event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
                    if enter and not shift:
                        self._submit(watched)
                        return True
        elif (
            watched is self.topbar
            and event.type() == QEvent.Type.MouseButtonPress
            and isinstance(event, QMouseEvent)
            and event.button() == Qt.MouseButton.LeftButton
        ):
            # Таскаем окно за шапку. Метки внутри topbar прокидывают событие сюда.
            handle = self.windowHandle()
            if handle is not None:
                handle.startSystemMove()
                return True
        elif event.type() == QEvent.Type.MouseButtonPress:
            mouse_event = event
            frame = self._chat_frame_for(watched)
            if (
                frame is not None
                and isinstance(mouse_event, QMouseEvent)
                and mouse_event.button() == Qt.MouseButton.LeftButton
            ):
                self._activate_chat(str(frame.property("chatId")))
                return True
        elif event.type() == QEvent.Type.ContextMenu and isinstance(event, QContextMenuEvent):
            frame = self._chat_frame_for(watched)
            if frame is not None:
                self._show_chat_menu(str(frame.property("chatId")), event.globalPos())
                return True
        return super().eventFilter(watched, event)
