# NF4 vs FP4 при QLoRA

**Что меняется при замене FP4 на NF4 при одинаковом дообучении?** На NVIDIA Tesla T4 после 64 шагов QLoRA у NF4 perplexity оказалась на **12,14% ниже**, чем у FP4. Пики памяти PyTorch совпали до байта. Повтор в обратном порядке дал тот же результат.

[Презентация в PDF](presentation/nf4-vs-fp4-qlora.pdf) · [PowerPoint](presentation/nf4-vs-fp4-qlora.pptx) · [Ноутбук](nf4_vs_fp4.ipynb) · [Открыть в Colab](https://colab.research.google.com/github/ggmaster913/nf4-vs-fp4-qlora/blob/main/nf4_vs_fp4.ipynb) · [Код эксперимента](experiment.py)

## Результаты на NVIDIA Tesla T4

| Метрика | NF4 | FP4 |
|---|---:|---:|
| Validation loss до обучения | 5,0565 | 5,1895 |
| Validation loss после 64 шагов | **4,4334** | 4,5628 |
| Perplexity до обучения | 157,04 | 179,38 |
| Perplexity после 64 шагов | **84,22** | 95,85 |
| Peak allocated, МиБ | 375,08 | 375,08 |
| Peak reserved, МиБ | 402,00 | 402,00 |

**Качество и память.** В этих условиях мы выбрали бы NF4. Модель лучше предсказывала следующий токен при тех же пиках памяти. Экономии VRAM по сравнению с FP4 мы не обнаружили. Относительную разницу рассчитали по неокруглённым значениям как `100 × (1 − PPL_NF4 / PPL_FP4)`.

У NF4 было преимущество уже после квантования, до обучения адаптеров. За 64 шага validation loss уменьшился у NF4 на 0,6231, у FP4 на 0,6267. Таким образом, FP4 сократил разрыв по loss, но сохранил более высокую итоговую perplexity. По этим данным нельзя заключить, что с NF4 адаптеры обучаются быстрее.

| Запуски | JSON с настройками и метриками | CSV с результатами |
|---|---|---|
| Основная пара на T4, NF4 → FP4 | [cuda/metrics.json](results/cuda/metrics.json) | [cuda/metrics.csv](results/cuda/metrics.csv) |
| Проверка порядка на той же T4, FP4 → NF4 | [cuda-reverse/metrics.json](results/cuda-reverse/metrics.json) | [cuda-reverse/metrics.csv](results/cuda-reverse/metrics.csv) |
| Предварительный опыт на CPU Apple M1 | [cpu/metrics.json](results/cpu/metrics.json) | [cpu/metrics.csv](results/cpu/metrics.csv) |

В предварительном опыте на CPU итоговая perplexity была 83,97 у NF4 и 94,56 у FP4. В таблице выше и качество, и память взяты из запусков на GPU. Повтор с тем же seed проверяет влияние порядка. Чтобы оценить разброс, потребуются пары с разными seed. Полученный результат относится к одной модели, одной выборке и одной конфигурации.

## Как сравнивали

- **Единственное изменение** в загрузчике весов — `bnb_4bit_quant_type`. Использовали Pythia-70M, 24 линейных слоя bitsandbytes, двойное квантование и вычисления FP32 с выключенным TF32. Проверяли тип и упаковку весов каждого слоя.
- **Данные** взяли из WikiText-2 raw. Использовали 128 полных блоков для обучения и 96 для валидации. Длина блока 96 токенов. После сдвига меток остаётся 9 120 целевых токенов валидации. Perplexity равна экспоненте среднего validation loss.
- **Дообучение** заняло 64 шага AdamW при batch size 2, learning rate 0,0002 и seed 42. Ранг LoRA 8, alpha 16, dropout 0, обучаемых параметров 393 216. Валидационные блоки отбирались с seed 7301.
- **Контроль условий.** Каждый формат запускали в отдельном процессе. В четырёх запусках совпали хеши идентификатора GPU, начальных весов адаптеров и обеих последовательностей токенов. Ревизии модели и датасета закреплены в коде и JSON.

## Как измеряли VRAM

После начальной валидации синхронизировали CUDA, очистили свободный кэш и вызвали `torch.cuda.reset_peak_memory_stats()`. После последнего шага оптимизатора снова синхронизировали CUDA и считали пики до итоговой валидации.

- `max_memory_allocated()` — максимум памяти тензоров за время обучения, **393 299 968 байт**.
- `max_memory_reserved()` — максимум памяти под управлением аллокатора PyTorch, включая кэш, **421 527 552 байта**.

Пики учитывают загруженную модель. Эти показатели не складывают, и они не охватывают все затраты контекста CUDA и других процессов. В обоих форматах массивы кодов линейных слоёв занимают 9 МиБ. В этот размер не входят масштабы квантования, остальные параметры модели, активации, градиенты и состояния оптимизатора.

## Воспроизведение

### Google Colab

[Открыть ноутбук](https://colab.research.google.com/github/ggmaster913/nf4-vs-fp4-qlora/blob/main/nf4_vs_fp4.ipynb), выбрать **Среда выполнения → Сменить среду выполнения → T4 GPU**, затем **Выполнить все**. Ноутбук выполнит обе пары и запишет четыре файла в `qlora-gpu-results.zip`. Если загрузка не началась автоматически, архив доступен на вкладке «Файлы» в Colab.

[Версия кода измерений](https://github.com/ggmaster913/nf4-vs-fp4-qlora/tree/f3821508a4376c138605d93fd9ee021ae557c429) работала в Google Colab на Linux с Python 3.13.18, PyTorch 2.14.1+cu130, CUDA 13.0 и bitsandbytes 0.49.2. Ноутбук использует установленную в Colab сборку PyTorch и фиксирует фактическую версию в JSON.

### Локальный запуск

В окружении с подходящей для вашей NVIDIA GPU сборкой PyTorch установите остальные пакеты из [requirements-gpu.txt](requirements-gpu.txt). Команды создают новые файлы в `run-output/`.

```bash
python -m pip install -r requirements-gpu.txt
python experiment.py --device cuda --output run-output/cuda
python experiment.py --device cuda --reverse-order --output run-output/cuda-reverse
```

При недоступной CUDA программа завершится с ошибкой. Предварительный CPU-опыт можно повторить в отдельном окружении с [requirements.txt](requirements.txt) командой `python experiment.py --device cpu --output run-output/cpu`.

Для проверки целостности опубликованных файлов GPU из корня репозитория выполните `(cd results && shasum -a 256 -c SHA256SUMS)`. [Контрольные суммы](results/SHA256SUMS) относятся к исходным файлам Colab. При новом запуске меняется как минимум время обучения.

## Источники

- [Dettmers et al., QLoRA, NeurIPS 2023](https://arxiv.org/abs/2305.14314)
- [Hugging Face Transformers, bitsandbytes](https://huggingface.co/docs/transformers/v4.57.0/en/quantization/bitsandbytes)
- [bitsandbytes 0.49.2, таблицы квантования](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/0.49.2/bitsandbytes/functional.py)
- [Pythia-70M](https://huggingface.co/EleutherAI/pythia-70m) и [WikiText-2](https://huggingface.co/datasets/Salesforce/wikitext)
- [PyTorch 2.14, управление памятью CUDA](https://docs.pytorch.org/docs/2.14/notes/cuda.html#memory-management)
