"""Worker для фонового выполнения инференса."""
import os
import sys
import torch
import multiprocessing

# Исправление для Python 3.14+ и Windows
try:
    multiprocessing.set_start_method('spawn', force=True)
except RuntimeError:
    pass

from pathlib import Path
from PyQt6.QtCore import QThread, pyqtSignal

from fast_ml_tools import LazyNet
from fast_ml_tools.ml.augmentations import (
    get_manga_panel_bubble_augmentation,
    get_grayscale_imagenet_augmentation,
    get_imagenet_encoder_augmentation,
    get_lungs_imagenet_encoder_augmentation,
)

# Реестр доступных функций аугментации (имя → функция)
AUGMENTATION_REGISTRY = {
    'get_manga_panel_bubble_augmentation': get_manga_panel_bubble_augmentation,
    'get_grayscale_imagenet_augmentation': get_grayscale_imagenet_augmentation,
    'get_imagenet_encoder_augmentation': get_imagenet_encoder_augmentation,
    'get_lungs_imagenet_encoder_augmentation': get_lungs_imagenet_encoder_augmentation,
}

# Функция аугментации по умолчанию
DEFAULT_AUGMENTATION_NAME = 'get_manga_panel_bubble_augmentation'


def get_model_in_channels(model) -> int:
    """Определяет количество входных каналов модели (по первому конволюционному слою энкодера)."""
    if hasattr(model, 'encoder') and hasattr(model.encoder, '_conv_stem'):
        return model.encoder._conv_stem.in_channels
    for module in model.modules():
        if isinstance(module, torch.nn.Conv2d):
            return module.in_channels
    return 3


def get_norm_from_pipeline(augmentation):
    """Достаёт (mean, std) из A.Normalize в пайплайне аугментации; (None, None) если нет.

    Нужна для тайлового инференса: tiled_predict_probs нормализует тайлы
    так же, как это делает val-пайплайн обучения.
    """
    from albumentations import Normalize
    for t in getattr(augmentation, 'transforms', None) or []:
        if isinstance(t, Normalize):
            return list(t.mean), list(t.std)
    return None, None


class InferenceWorker(QThread):
    """Фоновый поток для выполнения инференса модели."""

    # Сигналы для общения с UI
    progress_updated = pyqtSignal(int)  # Процент выполнения
    log_message = pyqtSignal(str)       # Сообщение лога
    preview_ready = pyqtSignal(str)     # Путь к изображению для предпросмотра
    finished_signal = pyqtSignal(bool, str)  # (успех, сообщение)
    cancelled_signal = pyqtSignal()     # Сигнал отмены

    def __init__(
        self,
        model_path: str,
        input_dir: str,
        output_dir: str,
        model_name: str = 'efficientnetb4_unet++_1ch',
        augmentation_fn_name: str = DEFAULT_AUGMENTATION_NAME,
        threshold: float = 0.5,
        overlay_color: tuple = (0, 255, 0),
        overlay_strength: float = 0.5,
        save_masks: bool = True,
        save_concat: bool = False,
        save_overlay: bool = True,
        batch_size: int = 50,
        num_workers: int = 2,
        save_workers: int = 4,
        use_tiling: bool = False,
        tile_size: int = 512,
        tile_stride: float | int | None = None,
        tile_pad_value: int = 0,
        tile_stitch_mode: str = "mean",
        parent=None
    ):
        super().__init__(parent)

        self.model_path = model_path
        self.input_dir = input_dir
        self.output_dir = output_dir
        self.model_name = model_name
        self.augmentation_fn_name = augmentation_fn_name
        self.threshold = threshold
        self.overlay_color = overlay_color
        self.overlay_strength = overlay_strength
        self.save_masks = save_masks
        self.save_concat = save_concat
        self.save_overlay = save_overlay
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.save_workers = save_workers

        # Тайлинг: обработка в нативном разрешении по перекрывающимся тайлам
        self.use_tiling = use_tiling
        self.tile_size = tile_size
        self.tile_stride = tile_stride
        self.tile_pad_value = tile_pad_value
        self.tile_stitch_mode = tile_stitch_mode

        self._is_cancelled = False
        self.lazynet = None
        self._tiled_mean = None
        self._tiled_std = None

    def cancel(self):
        """Отменяет выполнение задачи."""
        self._is_cancelled = True
        self.log_message.emit("Запрошена отмена операции...")

    def _detect_pipeline_channels(self, aug_fn) -> int | None:
        """Определяет число выходных каналов пайплайна аугментации на тестовом изображении."""
        import numpy as np
        try:
            dummy = np.full((64, 64, 3), 128, dtype=np.uint8)
            sample = aug_fn(phase='valid', size=(512, 512))(image=dummy)['image']
            return sample.shape[0]
        except Exception:
            return None

    def run(self):
        """Основной метод выполнения в фоновом потоке."""
        try:
            self.log_message.emit(f"Инициализация модели: {self.model_name}")

            # Разрешаем выбранную функцию аугментации
            aug_fn = AUGMENTATION_REGISTRY.get(self.augmentation_fn_name)
            if aug_fn is None:
                self.log_message.emit(
                    f"Неизвестная функция аугментации: {self.augmentation_fn_name}. "
                    f"Используем по умолчанию: {DEFAULT_AUGMENTATION_NAME}"
                )
                aug_fn = AUGMENTATION_REGISTRY[DEFAULT_AUGMENTATION_NAME]
            self.log_message.emit(f"Аугментация: {aug_fn.__name__}")

            # Создаем экземпляр LazyNet
            self.lazynet = LazyNet(
                model_name=self.model_name,
                augmentation_fn=aug_fn,
                device_id=0,
                verbose=False
            )

            # Логирование типа устройства
            if torch.cuda.is_available():
                device_count = torch.cuda.device_count()
                device_name = torch.cuda.get_device_name(0)
                self.log_message.emit(
                    f"Используемое устройство: CUDA (GPU) - {device_name} (Карт доступно: {device_count})")
            else:
                self.log_message.emit("Используемое устройство: CPU")

            # Загружаем веса
            self.log_message.emit(f"Загрузка весов из: {self.model_path}")
            self.lazynet.load_weights(self.model_path)
            self.log_message.emit("Модель успешно загружена")

            # Выбираем валидационный пайплайн: используем выбранную функцию аугментации,
            # а если число каналов не совпадает с числом входных каналов модели —
            # откатываемся к автоматическому выбору (1-канальная — grayscale,
            # 3-канальная — RGB с нормализацией ImageNet)
            in_channels = get_model_in_channels(self.lazynet.model)
            pipeline_channels = self._detect_pipeline_channels(aug_fn)
            if pipeline_channels == in_channels:
                self.lazynet.val_augmentation = aug_fn(phase='valid', size=(512, 512))
                self.log_message.emit(
                    f"Модель: {in_channels} канал(а/ов) — выбран пайплайн {aug_fn.__name__}"
                )
            else:
                if in_channels == 1:
                    self.lazynet.val_augmentation = get_manga_panel_bubble_augmentation(
                        phase='valid', size=(512, 512)
                    )
                    self.log_message.emit("Модель: 1 канал (grayscale) — пайплайн grayscale")
                else:
                    self.lazynet.val_augmentation = get_imagenet_encoder_augmentation(
                        phase='valid', size=(512, 512)
                    )
                    self.log_message.emit(
                        f"Модель: {in_channels} канала(ов) (RGB) — пайплайн с нормализацией ImageNet"
                    )
                self.log_message.emit(
                    f"Внимание: выбранная аугментация {aug_fn.__name__} несовместима "
                    f"с числом каналов модели ({in_channels}). "
                    f"Применен автоматический выбор пайплайна."
                )

            # Нормализация для тайлового инференса: та же, что в val-пайплайне
            self._tiled_mean, self._tiled_std = get_norm_from_pipeline(self.lazynet.val_augmentation)

            # Проверяем отмену перед началом инференса
            if self._is_cancelled:
                self.cancelled_signal.emit()
                return

            # Запускаем инференс с возможностью отмены
            self._run_inference_with_cancel()

        except KeyboardInterrupt:
            self.log_message.emit("Операция прервана пользователем")
            self.cancelled_signal.emit()
        except Exception as e:
            if not self._is_cancelled:
                error_msg = f"Ошибка: {str(e)}"
                self.log_message.emit(error_msg)
                self.finished_signal.emit(False, error_msg)
            else:
                self.cancelled_signal.emit()

        finally:
            # Освобождаем ресурсы
            if self.lazynet is not None:
                del self.lazynet
                import gc
                gc.collect()

    def _run_inference_with_cancel(self):
        """Запускает инференс с проверкой флага отмены."""
        import torch
        import cv2
        import numpy as np
        from tqdm import tqdm
        from torch.utils.data import DataLoader
        from concurrent.futures import ThreadPoolExecutor
        from fast_ml_tools.ml.datasets import InferenceDataset
        from fast_ml_tools.ml.utils import resolve_stride, tiled_predict_probs
        from fast_ml_tools.visualization import create_overlay_cv2

        self.lazynet.model.eval()

        valid_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.webp')
        all_files = [
            os.path.join(self.input_dir, f)
            for f in os.listdir(self.input_dir)
            if f.lower().endswith(valid_extensions)
        ]
        all_files.sort()

        if not all_files:
            self.log_message.emit(f"В папке {self.input_dir} не найдено изображений.")
            self.finished_signal.emit(True, "Готово!")
            return

        # ... (код создания папок masks_dir, concat_dir, overlays_dir) ...
        masks_dir = os.path.join(self.output_dir, 'masks') if self.save_masks else None
        concat_dir = os.path.join(self.output_dir, 'concat') if self.save_concat else None
        overlays_dir = os.path.join(self.output_dir, 'overlays') if self.save_overlay else None

        if masks_dir: os.makedirs(masks_dir, exist_ok=True)
        if concat_dir: os.makedirs(concat_dir, exist_ok=True)
        if overlays_dir: os.makedirs(overlays_dir, exist_ok=True)

        def identity_collate(my_batch):
            return my_batch

        inf_dataset = InferenceDataset(all_files)
        inf_loader = DataLoader(
            inf_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=False,
            collate_fn=identity_collate
        )

        total_batches = len(inf_loader)
        self.log_message.emit(f"Начало обработки: {len(all_files)} изображений в {total_batches} батчах...")

        if self.use_tiling:
            stride_px = resolve_stride(self.tile_size, self.tile_stride)
            overlap_pct = 100 - int(stride_px / self.tile_size * 100)
            self.log_message.emit(
                f"Тайлинг включён: tile_size={self.tile_size}, stride={stride_px}px "
                f"(перекрытие {overlap_pct}%), pad={self.tile_pad_value}, "
                f"объединение перекрытий: {self.tile_stitch_mode}"
            )

        executor = ThreadPoolExecutor(max_workers=self.save_workers)
        futures = []

        def _save_task(pmap, ow, oh, n, e, img_rgb):
            # Ресайз маски (для тайлинга pmap уже в нативном разрешении —
            # ресайз до (ow, oh) в этом случае является no-op)
            resized = cv2.resize(pmap, (ow, oh), interpolation=cv2.INTER_LINEAR)
            binary = (resized >= self.threshold).astype(np.uint8)

            # 1. Сохранение отдельной маски
            if self.save_masks and masks_dir:
                cv2.imwrite(os.path.join(masks_dir, f"{n}_mask.png"), binary * 255)

            # 2. Оверлей (маска, наложенная на изображение) — нужен
            #    и для отдельной папки overlays, и для конката
            overlay_img = None
            if (self.save_overlay and overlays_dir) or (self.save_concat and concat_dir):
                try:
                    overlay_img = create_overlay_cv2(
                        img_rgb, binary, color=self.overlay_color, alpha=self.overlay_strength
                    )
                    h, w = img_rgb.shape[:2]
                    if overlay_img.shape[:2] != (h, w):
                        overlay_img = cv2.resize(overlay_img, (w, h))
                except Exception as ex:
                    print(f"Ошибка создания оверлея {n}: {ex}")

            # 3. Сохранение оверлея отдельным файлом
            if self.save_overlay and overlays_dir and overlay_img is not None:
                try:
                    save_path = os.path.join(overlays_dir, f"{n}_overlay{e}")
                    cv2.imwrite(save_path, cv2.cvtColor(overlay_img, cv2.COLOR_RGB2BGR))
                except Exception as ex:
                    print(f"Ошибка сохранения оверлея {n}: {ex}")

            # 4. Сохранение тройного конката (Оригинал + Маска + Оверлей)
            if self.save_concat and concat_dir and overlay_img is not None:
                try:
                    mask_viz = np.stack([binary * 255] * 3, axis=-1)
                    h, w = img_rgb.shape[:2]
                    if mask_viz.shape[:2] != (h, w):
                        mask_viz = cv2.resize(mask_viz, (w, h))
                    concat_result = np.hstack([img_rgb, mask_viz, overlay_img])
                    save_path = os.path.join(concat_dir, f"{n}_viz{e}")
                    cv2.imwrite(save_path, cv2.cvtColor(concat_result, cv2.COLOR_RGB2BGR))
                except Exception as ex:
                    print(f"Ошибка сохранения конката {n}: {ex}")

        with torch.no_grad():
            for batch_idx, batch in enumerate(inf_loader):
                # Проверяем отмену между батчами
                if self._is_cancelled:
                    self.log_message.emit("Отмена операции...")
                    executor.shutdown(wait=False, cancel_futures=True)
                    self.cancelled_signal.emit()
                    return

                # Ветка тайлинга: карта вероятностей в нативном разрешении
                # (изображение не ресайзится, режется на перекрывающиеся тайлы)
                if self.use_tiling:
                    for item in batch:
                        if self._is_cancelled:
                            self.log_message.emit("Отмена операции...")
                            executor.shutdown(wait=False, cancel_futures=True)
                            self.cancelled_signal.emit()
                            return
                        if not item['valid']:
                            continue

                        prob_map_np = tiled_predict_probs(
                            self.lazynet.model,
                            item['image_rgb'],
                            tile_size=self.tile_size,
                            stride=self.tile_stride,
                            device=self.lazynet.device,
                            batch_size=self.batch_size,
                            mean=self._tiled_mean,
                            std=self._tiled_std,
                            pad_value=self.tile_pad_value,
                            stitch_mode=self.tile_stitch_mode,
                        )

                        orig_w, orig_h = item['original_size']
                        name, ext = os.path.splitext(item['filename'])
                        future = executor.submit(
                            _save_task, prob_map_np, orig_w, orig_h, name, ext, item['image_rgb']
                        )
                        futures.append(future)

                    # Обновляем прогресс по батчам
                    current_batch = batch_idx + 1
                    progress = int((current_batch / total_batches) * 100)
                    self.progress_updated.emit(progress)

                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    continue

                processed_tensors = []
                batch_metadata = []

                for item in batch:
                    if not item['valid']:
                        continue
                    augmented = self.lazynet.val_augmentation(image=item['image_rgb'])
                    processed_tensors.append(augmented['image'])
                    batch_metadata.append(item)

                if not processed_tensors:
                    continue

                input_batch = torch.stack(processed_tensors).to(self.lazynet.device, non_blocking=True)
                outputs = self.lazynet.model(input_batch)

                if outputs.shape[1] == 1:
                    probs = torch.sigmoid(outputs).squeeze(1)
                else:
                    probs = torch.softmax(outputs, dim=1)[:, 0, :, :]

                probs_cpu = probs.cpu().numpy()

                for i in range(len(batch_metadata)):
                    item = batch_metadata[i]
                    prob_map_np = probs_cpu[i]
                    orig_w, orig_h = item['original_size']
                    name, ext = os.path.splitext(item['filename'])

                    future = executor.submit(_save_task, prob_map_np, orig_w, orig_h, name, ext, item['image_rgb'])
                    futures.append(future)

                # Обновляем прогресс по батчам
                current_batch = batch_idx + 1
                progress = int((current_batch / total_batches) * 100)
                self.progress_updated.emit(progress)

                del input_batch, outputs, probs, probs_cpu, processed_tensors
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        # Ожидаем завершения записи
        for f in futures:
            if self._is_cancelled:
                break
            f.result()

        executor.shutdown(wait=True)

        if not self._is_cancelled:
            import gc
            gc.collect()
            self.log_message.emit(f"Готово! Результаты в {self.output_dir}")
            self.finished_signal.emit(True, "Готово!")