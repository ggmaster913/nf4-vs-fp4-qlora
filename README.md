# NF4 vs FP4 при QLoRA

Проект № 19 для защиты по ПП. Проверяем, влияет ли способ представления 4-битных весов на качество предсказания следующего токена и пиковый расход видеопамяти.

- [Презентация PowerPoint](presentation/nf4-vs-fp4-qlora.pptx), [PDF](presentation/nf4-vs-fp4-qlora.pdf) и [текст выступления](presentation/tekst-vystupleniya.md).
- [Ноутбук](nf4_vs_fp4.ipynb) с задачами, кодом, таблицей и выводами. [Открыть в Colab](https://colab.research.google.com/github/ggmaster913/nf4-vs-fp4-qlora/blob/main/nf4_vs_fp4.ipynb).
- [Код эксперимента](experiment.py), [сырые результаты JSON](results/cpu/metrics.json) и [таблица CSV](results/cpu/metrics.csv).

## Задачи и протокол

1. Сравнить два запуска QLoRA на одном чекпоинте **Pythia-70M** и одинаковых батчах из **WikiText-2 raw**. В загрузчике весов меняется только `bnb_4bit_quant_type` между `nf4` и `fp4`.
2. Измерить validation loss и perplexity до и после обучения. Чем ниже эти метрики, тем лучше модель предсказывает следующий токен.
3. Сравнить пиковые `allocated` и `reserved` в CUDA на одной NVIDIA GPU. Записать размер упакованных массивов весов как отдельную метрику.

Оба запуска используют 64 шага AdamW, batch size 2, блоки по 96 токенов, seed 42 и learning rate 0,0002. Ранг LoRA равен 8, alpha равна 16. В обоих случаях включено двойное квантование, вычисления выполняются в FP32. Фиксированные ревизии чекпоинта и датасета указаны в коде и JSON. Для обучения взяты 128 блоков из train, для оценки 96 из validation. На валидации оцениваются 9 120 следующих токенов. Код проверяет формат и упаковку 24 линейных слоёв.

## Результат

Оба запуска реально выполнены на CPU Apple M1 с PyTorch 2.9.1 и bitsandbytes 0.49.2.

| Метрика | NF4 | FP4 |
|---|---:|---:|
| Perplexity до обучения | 157,26 | 179,21 |
| Perplexity после 64 шагов | **83,97** | 94,56 |
| Validation loss после обучения | **4,4305** | 4,5492 |
| Упакованные веса линейных слоёв, МиБ | 9,00 | 9,00 |
| Пик CUDA allocated / reserved, МиБ | н/д | н/д |

**Вывод.** В этой паре perplexity после обучения у NF4 на **11,20% ниже** относительно FP4. Часть различия была заметна до первого шага обучения. Размер упакованных 4-битных массивов совпал. Замер пиковой VRAM остаётся открытым, поскольку обе опубликованные попытки выполнены на CPU. Результат по качеству описывает одну модель, одну validation-выборку и один seed.

## Воспроизведение

### Colab с NVIDIA GPU

Откройте [ноутбук в Colab](https://colab.research.google.com/github/ggmaster913/nf4-vs-fp4-qlora/blob/main/nf4_vs_fp4.ipynb). В Colab выберите **Среда выполнения → Сменить среду выполнения → T4 GPU**, затем **Выполнить все**. Ноутбук сохранит `run-output/metrics.json` и `run-output/metrics.csv` и покажет ссылки для скачивания. Для CPU установите `DEVICE = "cpu"` в ячейке запуска.

### Локальный запуск

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python experiment.py --device cpu --output run-output/cpu
```

Для CUDA установите сборку PyTorch с CUDA и запустите `python experiment.py --device cuda --output run-output/cuda`. После исходной оценки и непосредственно перед обучением код сбрасывает пиковые счётчики CUDA. После обучения он сохраняет пики памяти тензоров и памяти, зарезервированной аллокатором PyTorch. Упакованные веса не включают масштабы блоков. Результаты разных устройств могут различаться.

## Источники

- [Dettmers et al., QLoRA, NeurIPS 2023](https://arxiv.org/abs/2305.14314)
- [Hugging Face Transformers, bitsandbytes](https://huggingface.co/docs/transformers/v4.57.0/en/quantization/bitsandbytes)
- [bitsandbytes 0.49.2, таблицы квантования](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/0.49.2/bitsandbytes/functional.py)
- [Pythia-70M](https://huggingface.co/EleutherAI/pythia-70m) и [WikiText-2](https://huggingface.co/datasets/Salesforce/wikitext)
- [PyTorch, max_memory_allocated](https://docs.pytorch.org/docs/stable/generated/torch.cuda.max_memory_allocated.html) и [max_memory_reserved](https://docs.pytorch.org/docs/stable/generated/torch.cuda.max_memory_reserved.html)
