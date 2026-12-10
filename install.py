#!/usr/bin/env python3
"""
Скрипт установки LazyNet Inference App для новых пользователей.

Шаги:
  1. Проверка версии Python (нужно >= 3.10);
  2. Создание виртуального окружения venv/ (если ещё нет);
  3. Обновление pip;
  4. Установка PyTorch: GPU-сборка (индекс cu128), если найден рабочий
     nvidia-smi, иначе CPU-сборка; переопределяется флагами --cuda / --cpu;
  5. Установка fast_ml_tools из локального wheel (custom_libs/*.whl, --no-deps);
  6. Установка остальных зависимостей из requirements.txt;
  7. Проверка установки: импорт fast_ml_tools и API тайлинга.

Запуск:
  ./install.sh                 # Linux/macOS (обёртка над install.py)
  python3 install.py           # Linux/macOS
  python install.py            # Windows (или install_windows.bat)

Флаги:
  --cpu       принудительно CPU-сборка torch
  --cuda      принудительно GPU-сборка torch (cu128)
  --dry-run   показать команды, которые будут выполнены, ничего не запуская
"""
import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV_DIR = ROOT / "venv"
REQUIREMENTS_FILE = ROOT / "lazy_net_inference_app" / "requirements.txt"
CUSTOM_LIBS_DIR = ROOT / "custom_libs"

MIN_PYTHON = (3, 10)
TORCH_CUDA_INDEX = "https://download.pytorch.org/whl/cu128"
TORCH_CPU_INDEX = "https://download.pytorch.org/whl/cpu"

IS_WINDOWS = sys.platform.startswith("win")

# Пакеты, которые ставятся отдельно: torch — под конкретное железо,
# fast-ml-tools — из локального wheel. Остальные — из requirements.txt.
TORCH_PACKAGES = ("torch", "torchvision")

SMOKE_CHECK_CODE = (
    "import fast_ml_tools\n"
    "from fast_ml_tools import LazyNet, LazyNetOptuna\n"
    "from fast_ml_tools.ml.utils import tiled_predict_probs, resolve_stride\n"
    "from fast_ml_tools.ml.augmentations import (\n"
    "    get_manga_panel_bubble_augmentation,\n"
    "    get_grayscale_imagenet_augmentation,\n"
    "    get_imagenet_encoder_augmentation,\n"
    "    get_lungs_imagenet_encoder_augmentation,\n"
    ")\n"
    "print(fast_ml_tools.__version__)\n"
)


def venv_python() -> Path:
    """Путь к интерпретатору внутри venv (зависит от ОС)."""
    if IS_WINDOWS:
        return VENV_DIR / "Scripts" / "python.exe"
    return VENV_DIR / "bin" / "python"


def detect_cuda() -> tuple[bool, str | None]:
    """Определяет наличие рабочего GPU NVIDIA по nvidia-smi.

    Возвращает (gpu_доступен, версия_cuda_драйвера_или_None).
    """
    if shutil.which("nvidia-smi") is None:
        return False, None
    try:
        result = subprocess.run(
            ["nvidia-smi"], capture_output=True, text=True, timeout=15,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False, None
    if result.returncode != 0:
        return False, None
    match = re.search(r"CUDA Version:\s*(\d+\.\d+)", result.stdout)
    return True, match.group(1) if match else None


def parse_requirements() -> tuple[list[str], list[str]]:
    """Разбирает requirements.txt.

    Возвращает (спеки torch/torchvision, остальные спеки).
    Спек fast-ml-tools пропускается: библиотека ставится из локального wheel.
    У старых пинов с локальной версией (torch==2.11.0+cu128) отбрасывается
    суффикс '+cu128' — он привязан к конкретному индексу и ломает CPU-установку.
    """
    if not REQUIREMENTS_FILE.exists():
        raise SystemExit(f"Не найден файл зависимостей: {REQUIREMENTS_FILE}")

    torch_specs, other_specs = [], []
    for raw_line in REQUIREMENTS_FILE.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        name = re.split(r"[<>=!~\[;]", line, maxsplit=1)[0].strip().lower()
        line = re.sub(r"\+[A-Za-z0-9_.]+$", "", line)
        if name in TORCH_PACKAGES:
            torch_specs.append(line)
        elif name == "fast-ml-tools":
            continue
        else:
            other_specs.append(line)
    return torch_specs, other_specs


class Installer:
    """Последовательный установщик с поддержкой dry-run."""

    def __init__(self, dry_run: bool, torch_mode: str):
        self.dry_run = dry_run
        self.torch_mode = torch_mode  # 'cuda' | 'cpu'

    def run(self, cmd: list, capture: bool = False):
        """Печатает и выполняет команду; в dry-run только печатает."""
        printable = " ".join(
            f'"{part}"' if " " in str(part) else str(part) for part in cmd
        )
        print(f"  $ {printable}")
        if self.dry_run:
            return None
        result = subprocess.run(
            [str(part) for part in cmd], cwd=ROOT,
            capture_output=capture, text=True,
        )
        if result.returncode != 0:
            if capture and result.stderr:
                print(result.stderr.strip())
            raise SystemExit(f"Команда завершилась с кодом {result.returncode}")
        return result

    # --- Шаги ----------------------------------------------------------------

    def check_python(self):
        print("\n[1/7] Проверка Python")
        version = sys.version_info
        if version < MIN_PYTHON:
            raise SystemExit(
                f"Нужен Python {'.'.join(map(str, MIN_PYTHON))}+, "
                f"запущено на {version.major}.{version.minor}. "
                "Установите актуальный Python и повторите."
            )
        print(f"  Python {version.major}.{version.minor}.{version.micro} — подходит")

    def create_venv(self):
        print("\n[2/7] Виртуальное окружение")
        py = venv_python()
        if VENV_DIR.exists():
            print(f"  {VENV_DIR.name}/ уже существует — используем его")
        else:
            print("  Создаю venv/ …")
            self.run([sys.executable, "-m", "venv", VENV_DIR])
        if self.dry_run:
            return
        if not py.exists():
            raise SystemExit(
                f"Не найден интерпретатор {py}. Удалите venv/ и повторите установку."
            )
        result = self.run(
            [py, "-c",
             "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"],
            capture=True,
        )
        major, minor = map(int, result.stdout.strip().split("."))
        if (major, minor) < MIN_PYTHON:
            raise SystemExit(
                f"В venv/ Python {major}.{minor}, нужно >= "
                f"{'.'.join(map(str, MIN_PYTHON))}. Удалите venv/ и повторите "
                "(скрипт должен запускаться актуальным системным Python)."
            )

    def upgrade_pip(self):
        print("\n[3/7] Обновление pip")
        self.run([venv_python(), "-m", "pip", "install", "--upgrade", "pip"])

    def install_torch(self):
        print("\n[4/7] PyTorch")
        index = TORCH_CUDA_INDEX if self.torch_mode == "cuda" else TORCH_CPU_INDEX
        torch_specs, _ = parse_requirements()
        specs = torch_specs or ["torch", "torchvision"]
        mode_label = "GPU (cu128)" if self.torch_mode == "cuda" else "CPU"
        print(f"  Сборка: {mode_label}, индекс: {index}")
        self.run([venv_python(), "-m", "pip", "install", "--index-url", index, *specs])

    def install_library(self):
        print("\n[5/7] Библиотека fast_ml_tools (локальный wheel)")
        wheels = sorted(CUSTOM_LIBS_DIR.glob("*.whl"))
        if not wheels:
            raise SystemExit(
                f"В {CUSTOM_LIBS_DIR} нет .whl файла. Восстановите его из репозитория "
                "или установите библиотеку с GitHub: "
                "pip install git+https://github.com/HGreender/LazyNet-fast-ML-tools.git@dev"
            )
        wheel = wheels[-1]  # последний по имени — самая свежая версия
        print(f"  Wheel: {wheel.name}")
        self.run([venv_python(), "-m", "pip", "install", "--no-deps", wheel])

    def install_requirements(self):
        print("\n[6/7] Остальные зависимости")
        _, other_specs = parse_requirements()
        if not other_specs:
            print("  Нечего устанавливать — пропускаю")
            return
        self.run([venv_python(), "-m", "pip", "install", *other_specs])

    def smoke_check(self):
        print("\n[7/7] Проверка установки")
        if self.dry_run:
            print("  (dry-run: проверка пропущена)")
            return
        result = self.run([venv_python(), "-c", SMOKE_CHECK_CODE], capture=True)
        version = result.stdout.strip().splitlines()[-1]
        print(
            f"  fast_ml_tools {version}: импорт OK, API тайлинга доступен — "
            "установка корректна"
        )

    def finish(self):
        print("\n" + "=" * 60)
        if self.dry_run:
            print("Dry-run завершён: команды показаны, ничего не выполнено.")
            return
        print("Установка завершена! Запуск приложения:")
        if IS_WINDOWS:
            print("  run_windows.bat")
        else:
            print("  ./run_linux.sh")
        print("Параметры инференса настраиваются в интерфейсе и сохраняются в config.json.")


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Установка LazyNet Inference App: "
            "venv + PyTorch (GPU/CPU) + fast_ml_tools + зависимости"
        ),
    )
    torch_group = parser.add_mutually_exclusive_group()
    torch_group.add_argument(
        "--cpu", action="store_true", help="принудительно CPU-сборка torch",
    )
    torch_group.add_argument(
        "--cuda", action="store_true", help="принудительно GPU-сборка torch (cu128)",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="показать команды, которые будут выполнены, ничего не запуская",
    )
    args = parser.parse_args()

    print("LazyNet Inference App — установка")
    print(f"Каталог проекта: {ROOT}")

    # Определяем режим установки torch
    if args.cpu:
        torch_mode = "cpu"
    elif args.cuda:
        torch_mode = "cuda"
    else:
        has_gpu, driver_cuda = detect_cuda()
        if has_gpu:
            torch_mode = "cuda"
            print(
                f"Обнаружен GPU NVIDIA (драйвер CUDA: {driver_cuda or 'версия неизвестна'}) "
                "— будет установлена GPU-сборка torch"
            )
            if driver_cuda and tuple(map(int, driver_cuda.split("."))) < (12, 8):
                print("Внимание: драйвер CUDA < 12.8 — сборка cu128 может не запуститься.")
                print("При необходимости переустановите: python install.py --cpu")
        else:
            torch_mode = "cpu"
            print("GPU NVIDIA не обнаружен — будет установлена CPU-сборка torch "
                  "(флаг --cuda принудительно ставит GPU-сборку)")

    installer = Installer(dry_run=args.dry_run, torch_mode=torch_mode)
    installer.check_python()
    installer.create_venv()
    installer.upgrade_pip()
    installer.install_torch()
    installer.install_library()
    installer.install_requirements()
    installer.smoke_check()
    installer.finish()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit("\nПрервано пользователем")