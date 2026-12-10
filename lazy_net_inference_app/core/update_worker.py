"""Фоновый воркер: проверка и подтягивание обновлений приложения из git."""
import subprocess
import sys
from pathlib import Path
from PyQt6.QtCore import QThread, pyqtSignal

# Каталог проекта (где лежит main.py)
APP_DIR = Path(__file__).resolve().parent.parent
REMOTE = "origin"
BRANCH = "main"


class UpdateWorker(QThread):
    """Проверяет новые коммиты ветки main и при наличии подтягивает их."""

    # (статус, сообщение, количество новых коммитов)
    # статус: "up_to_date" | "updated" | "error"
    result = pyqtSignal(str, str, int)
    log_message = pyqtSignal(str)

    def run(self):
        try:
            self._log("Проверка обновлений…")
            self._git("fetch", REMOTE, BRANCH)

            count = self._count_new_commits()
            if count == 0:
                self.result.emit("up_to_date", "Приложение актуально", 0)
                return

            self._log(f"Найдено новых коммитов: {count}")

            # Не трогаем грязное рабочее дерево
            dirty = self._git("status", "--porcelain").stdout.strip()
            if dirty:
                self.result.emit(
                    "error",
                    "Есть незакоммиченные локальные изменения — обновление "
                    "пропущено. Сначала закоммитьте или отложите (stash) изменения.",
                    0,
                )
                return

            old_head = self._git("rev-parse", "HEAD").stdout.strip()
            self._git("merge", "--ff-only", f"{REMOTE}/{BRANCH}")

            # Если в обновлении изменился wheel библиотеки — переустановить его
            # в активное окружение (иначе инференс упадёт на новом API библиотеки)
            lib_error = self._reinstall_library_if_changed(old_head)
            if lib_error:
                self.result.emit("error", lib_error, count)
                return

            self.result.emit("updated", f"Подтянуто новых коммитов: {count}", count)
        except Exception as e:
            self.result.emit("error", str(e), 0)

    def _git(self, *args, timeout: int = 60):
        """Выполняет git-команду в каталоге проекта, бросает исключение при ошибке."""
        proc = subprocess.run(
            ["git", *args],
            cwd=APP_DIR,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if proc.returncode != 0:
            msg = proc.stderr.strip() or f"git {' '.join(args)} завершилась с кодом {proc.returncode}"
            raise RuntimeError(msg)
        return proc

    def _count_new_commits(self) -> int:
        """Сколько коммитов в origin/main ещё нет в локальном HEAD."""
        proc = self._git("rev-list", f"HEAD..{REMOTE}/{BRANCH}", "--count")
        return int(proc.stdout.strip() or 0)

    def _reinstall_library_if_changed(self, old_head: str) -> str | None:
        """
        Переустанавливает wheel из custom_libs/, если он изменился
        между old_head и текущим HEAD.

        Используется текущий интерпретатор (sys.executable), чтобы wheel
        попал в активное venv приложения. Зависимости не подтягиваются
        (--no-deps): базовые зависимости уже установлены, а новые
        (например, pycocotools для mAP-метрик) при инференсе не нужны.

        Возвращает None при успехе (или если wheel не менялся),
        иначе — текст ошибки с инструкцией для ручной переустановки.
        """
        # Pathspec с префикс ":/" — от корня репозитория (git выполняется
        # из подкаталога lazy_net_inference_app/, обычный pathspec был бы
        # относительным к cwd и не нашёл бы custom_libs/)
        proc = self._git("diff", "--name-only", old_head, "HEAD", "--", ":/custom_libs/")
        repo_root = Path(self._git("rev-parse", "--show-toplevel").stdout.strip())
        changed_wheels = [
            repo_root / line.strip()
            for line in proc.stdout.splitlines()
            if line.strip().endswith(".whl")
        ]
        # Удалённые в обновлении wheel-файлы пропускаем
        changed_wheels = [w for w in changed_wheels if w.exists()]
        if not changed_wheels:
            return None

        for wheel in changed_wheels:
            self._log(f"Обновлён wheel библиотеки: {wheel.name} — переустанавливаю…")
            proc = subprocess.run(
                [sys.executable, "-m", "pip", "install",
                 "--force-reinstall", "--no-deps", str(wheel)],
                cwd=repo_root,
                capture_output=True,
                text=True,
                timeout=300,
            )
            if proc.returncode != 0:
                lines = (proc.stderr or proc.stdout).strip().splitlines()
                detail = lines[-1] if lines else "неизвестная ошибка pip"
                return (
                    f"Обновление из git выполнено, но не удалось переустановить "
                    f"{wheel.name}: {detail}. Выполните вручную: "
                    f"pip install --force-reinstall --no-deps custom_libs/{wheel.name} "
                    f"и перезапустите приложение."
                )
            self._log(f"Библиотека переустановлена: {wheel.name}")
        return None

    def _log(self, message: str):
        self.log_message.emit(message)