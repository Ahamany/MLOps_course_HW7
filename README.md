# Практика с MLflow и ONNX

Проект показывает, как отслеживать эксперименты и управлять версиями классификатора Wine в MLflow. В отдельном примере предобученная EfficientNet-B0 экспортируется из PyTorch и TensorFlow в ONNX. Ещё один скрипт разбирает причину появления `NaN` при обратном проходе PyTorch.

## Установка

Для запуска нужны `uv` и Python 3.12. Команды выполняются из корня проекта. Полный сценарий проверен на Linux x86_64 с CPU.

```bash
uv sync --locked
```

## MLflow Tracking и Model Registry

Запустите локальный сервер в отдельном терминале. Метаданные хранятся в SQLite, артефакты — в `tracking/artifacts`. Интерфейс MLflow доступен по адресу `http://127.0.0.1:5050`.

```bash
mkdir -p tracking
uv run --locked mlflow server --host 127.0.0.1 --port 5050 --workers 1 \
  --backend-store-uri sqlite:///tracking/mlflow.db \
  --artifacts-destination ./tracking/artifacts
```

В другом терминале запустите два обучения. В Wine три класса и 13 числовых признаков. Для обоих запусков используется одно стратифицированное разбиение. `StandardScaler` обучается вместе с логистической регрессией на тренировочной выборке. В эксперимент `wine` записываются гиперпараметр `C`, точность на тестовой выборке и артефакт модели с примером входных данных.

```bash
uv run --locked python registry/01_register.py 0.1
uv run --locked python registry/01_register.py 1.0
```

В артефакте классификатора фиксируются зависимости для предсказания. Полная среда проекта зафиксирована в `uv.lock`.

В контрольном запуске обе модели правильно классифицировали все 45 примеров тестовой выборки.

В пустом реестре появятся версии `1` и `2` модели `wine-classifier`. Если реестр уже содержит версии, используйте номера из вывода скрипта. В примере первая версия получает стадию `Staging`, псевдоним `champion` указывает на вторую. Загрузка доступна по версии, стадии или псевдониму.

```bash
uv run --locked python registry/02_stage.py 1 Staging
uv run --locked python registry/03_alias.py champion 2
uv run --locked python registry/04_load.py models:/wine-classifier/1
uv run --locked python registry/04_load.py models:/wine-classifier/Staging
uv run --locked python registry/04_load.py models:/wine-classifier@champion --sample-index 75
```

Стадии оставлены для знакомства с устаревшим API MLflow, поэтому операция перехода может вывести предупреждение. Чтобы переключить модель, переназначьте `champion`. URI для загрузки останется тем же. Чтобы подключиться к другому серверу, задайте `MLFLOW_TRACKING_URI`. [Документация MLflow](https://www.mlflow.org/docs/latest/ml/model-registry/workflow/#migrating-from-stages)

## Экспорт EfficientNet-B0 в ONNX

При первом экспорте библиотеки скачивают веса ImageNet. Скрипты сохраняют PyTorch ONNX, SavedModel TensorFlow и ONNX из SavedModel в каталоге `models/`.

```bash
uv run --locked python onnx/01_pytorch_to_onnx.py
uv run --locked python onnx/02_tf_saved_model.py
uv run --locked python -m tf2onnx.convert \
  --saved-model models/efficientnet_b0_saved_model \
  --signature_def serving_default --opset 18 \
  --output models/efficientnet_b0_tf.onnx
uv run --locked python onnx/03_onnx_inference.py
```

ONNX Runtime выводит по три наиболее вероятных класса для каждой модели. PyTorch принимает нормализованные тензоры `NCHW` и возвращает логиты, к которым скрипт применяет softmax. TensorFlow принимает RGB в диапазоне `[0, 255]` с раскладкой `NHWC`. Нормализация и softmax уже включены в модель. Чтобы проверить другое изображение, передайте путь первым аргументом скрипта инференса.

Изображение `data/astronaut.png` — фотография Айлин Коллинз из публичного архива NASA. [Сведения об изображении](https://scikit-image.org/docs/stable/api/skimage.data#skimage.data.astronaut)

## Диагностика градиентов

Маска исключает `log(0)` из значения функции потерь, поэтому оно остаётся конечным. При обратном проходе производная в этой позиции приводит к `0/0`, и в градиенте появляется `NaN`. Флаг `--anomaly` останавливает обратный проход и указывает на `LogBackward0`. С `--fix` исключённое значение заменяется на `1` до вычисления логарифма, и его градиент становится нулём.

```bash
uv run --locked python gradients/01_detect_anomaly.py
uv run --locked python gradients/01_detect_anomaly.py --anomaly
uv run --locked python gradients/01_detect_anomaly.py --anomaly --fix
```
