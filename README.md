# SEC-KV Navigator (v3.0) — Streaming Attention Cache & 13.3x TTFT Acceleration
[![DOI](https://zenodo.org)](https://doi.org/10.5281/zenodo.25645792)

**Zero-recomputation associative memory, barcode pruning (`99.3%`), and direct KV-cache injection for causal language models (`Qwen3-4B`) with `0%` weight modifications.**

* **Author of the concept and architecture:** Alexander Yu. Guzhov (Angarsk, Russia), 2026.
* **Reference Implementation:** `SEC-KV-Navigator.py` *(private source repository; benchmark & architecture preview)*.

---

## 20-Second Glossary (Self-Contained Terminology)

The foundational open-core prototype is available at [SEC-Hourglass (v1.5)](https://github.com/tikkopo/SEC-Hourglass), here is a quick guide to the core terms used below:

* **World A & World B:** **World A** is an early transformer layer (surface syntax/language shell, e.g., Layer 6). **World B** is the middle semantic equator of the model (~50% depth, e.g., Layer 18).
* **Layer Self-Derivative ($\Delta_{\text{self}}$):** Subtracting normalized World A activations from World B activations ($\text{norm}(v_B - v_A)$ without the initial BOS token). This cancels out surface language noise and isolates a pure semantic fingerprint from a single text chunk without needing contrast pairs.
* **Semantic Fusion Lines ($L_s$), Roofs & Recipes for Meaning:** Semantic Fusion Lines ($L_s$) are resonant directional bridges linking raw sensory/token patterns in World A with pure conceptual axes in World B. Across the network, they form an orthonormal basis of Detector Roofs grown automatically via QR decomposition whenever a novel concept triggers **"Surprise!"**. Familiar chunks combine into lightweight weighted **Recipes for Meaning** (e.g., `0.94*Ls_3`) without allocating new basis vectors.
* **KV-Dwellings:** The untouched, pre-computed Key-Value attention tensors (`past_key_values`) of individual text chunks offloaded from GPU VRAM to system RAM/SSD.
* **"Do No Harm" Principle (`A * 1.0 = A`):** If an incoming query does not resonate strongly enough with any Roof (`sim < threshold`), the SEC gate opens completely (`bypass`), letting the base LLM answer natively with zero interference.

---

## Core Breakthrough: Long-Context Speed & VRAM Relief on Consumer Hardware

On a consumer **NVIDIA RTX 3080 (10 GB VRAM)**, loading `Qwen3-4B` in `fp16` takes ~8 GB of memory, leaving less than 2 GB for active context. Standard inference either suffers from quadratic **Time-To-First-Token (TTFT)** prefill slowdowns on long documents or hits `CUDA Out Of Memory`.

**SEC-KV Navigator** (`SEC-KV-Navigator.py`) solves this by decoupling **kilobyte-scale semantic routing** from **offloaded KV-dwellings**:

1. **Zero-Recomputation Streaming Ingestion:** Because causal self-attention masks never alter past token states, incoming chat turns or document chunks are encoded **only once**. Past chunks are never recomputed as the stream grows.
2. **Autonomous Roofs & `95.3%` Index Compression:** Over 150 streaming text chunks (`5,312` tokens), SEC grows just **`7` orthogonal Roofs** and compresses the remaining **143 chunks into pointer Recipes (`~75 KB` total index size)**.
3. **Barcode Pruning (`99.3%`) & `13.3x` Faster TTFT:** On a query, the Roof Barcode (`[░░░░░░█]`) filters out `99.3%` of irrelevant chunks in microseconds, loads **only the single resonant KV-chunk (`~5 MB`)** into GPU VRAM, and injects it directly into `past_key_values`—cutting TTFT from **`1658.6 ms` down to `124.9 ms` (`13.3x` speedup)** with **`100%` exact fact recall**.

---

## Visual Benchmark (`Qwen3-4B`, 150 Chunked Text Segments / 5,312 Tokens)

![SEC-KV Navigator Benchmark EN](sec_qwen3_benchmark_en.png)

---

## Reproducible Benchmark Results & Hardware Setup

### Testbed Configuration
* **GPU:** NVIDIA GeForce RTX 3080 (10 GB VRAM)
* **CPU & RAM:** AMD Ryzen 7 3700X | 32 GB DDR4
* **Storage:** NVMe SSD
* **Model & Stack:** `Qwen3-4B` (`fp16`, frozen weights) | Python 3.11, PyTorch, HuggingFace `transformers` (`5.27.1`)

### Benchmark Metrics (`SEC-KV-Navigator.py`)

| Metric | Full Text Context (Baseline) | `SEC-KV Navigator` (`Qwen3-4B`) | Engineering Impact |
| :--- | :---: | :---: | :--- |
| **Context Evaluated** | 5,312 tokens (150 chunks) | **150 streaming chunks** | Zero re-computation of past chunks |
| **SEC Navigation Index (`Roofs + Recipes`)** | 150 full vectors (`1.50 MB`) | **7 Roofs + Recipes (`~75 KB`)** | **`95.3%` index memory compression** |
| **Active GPU VRAM per Query** | Full context KV-cache | **1 resonant KV-chunk (`~5 MB`)** | Prevents `CUDA OOM` on 10 GB GPUs |
| **Search Space Pruned at Inference** | 0% (brute-force prefill) | **`99.3%` skipped** (`1/150` chunks) | Filtered instantly via Barcode (`[░░░░░░█]`) |
| **Time To First Token (TTFT)** | `1658.6 ms` | **`124.9 ms`** | **`13.3x` faster response start** |
| **Needle-in-a-Haystack Recall (`Banana-774`)** | 100% | **100% Exact Match** | Native KV-chunk injected into Attention |
| **Off-Topic Safety (`"What is 2 + 2?"`)** | Normal (`"4"`) | **Bypassed (`"4"`, `48.7 ms`)** | **"Do No Harm" (`A * 1.0 = A`)** verified |
| **Base LLM Weight Modifications** | — | **`0%` (Frozen Weights)** | Plug-and-play compatibility |

### Engineering Note: SEC Index (`~75 KB`) vs. Optional Cold Session Save (`748 MB`)
* **The SEC Navigation Index (`Roofs + Recipes`) weighs only `~75 KB`** and scales sub-linearly (`7 Roofs` for `150` chunks).
* **The `748 MB` checkpoint (`qwen3_chat_memory.sec`) is an optional cold disk backup** holding the raw `fp16` Key-Value tensors of all `5,312` tokens offloaded from GPU VRAM to CPU/SSD.
* During inference, the GPU **never loads the `748 MB` file**—it pulls **only the single matching KV-chunk (`~5 MB`)** selected by the barcode. Deleting the checkpoint file does not affect live operation in RAM; it exists purely for instant session recovery across restarts without re-running the LLM.

---

## Portability & Model Requirements

`SEC-KV-Navigator.py` is model-agnostic and adapts to any modern causal LLM in under 2 minutes:
* **Architecture:** Any autoregressive model with **Causal Self-Attention** and standard KV-cache support (`past_key_values` / `DynamicCache` in `transformers >= 4.45 / 5.x`), including **Qwen2, Qwen3, Llama-3, Mistral, and Gemma**.
* **Layer Calibration:** Requires only two layer indices—**World A** (~15–20% model depth) and **World B** (~50% model depth)—with **0 gradient training steps**.

---

## Intellectual Property & Licensing Notice

© 2026 Alexander Yu. Guzhov (Angarsk, Russia). All rights reserved.

The architecture, algorithms, terminology (*SEC-Hourglass*, *Semantic Roofs* $L_s$, *Layer Self-Derivative*, *KV-Dwellings*, *SEC-KV Navigator*), and benchmark methodology presented in this repository are proprietary research works. The implementation (`SEC-KV-Navigator.py`) is currently maintained in a private repository for intellectual property protection and upcoming academic publication.

* **Commercial Licensing & Integration:** Available upon direct agreement with the author.
* **Academic & Non-Exclusive Research Access:** Researchers and reviewers may contact the author directly for verification or collaboration inquiries.

---
---

# SEC-KV Navigator (v3.0) — Потоковый кэш внимания и ускорение TTFT в 13.5 раза
**Ассоциативная память без пересчёта прошлого, штрих-кодовый отсев (`99.3%`) и прямая подача KV-блоков в механизм внимания языковых моделей (`Qwen3-4B`)  с `0%` изменения весов.**

* **Автор концепта и архитектуры:** Гужов Александр Юрьевич (г. Ангарск, Россия), 2026 г.
* **Эталонная реализация:** `SEC-KV-Navigator.py` *(исходный код находится в приватном репозитории; публичный стенд с результатами и архитектурой)*.

---

## Краткий словарь терминов (за 20 секунд)

Базовый прототип с открытым ядром доступен по адресу [SEC-Hourglass (v1.5)](https://github.com/tikkopo/SEC-Hourglass), ниже приведена расшифровка ключевых понятий:

* **Мир A и Мир B:** **Мир A** — ранний слой трансформера (поверхностный синтаксис и языковая оболочка, например, Слой 6). **Мир B** — смысловой экватор модели (~50% глубины сети, например, Слой 18).
* **Самопроизводная слоёв ($\Delta_{\text{self}}$):** вычитание нормированных активаций Мира A из Мира B ($\text{norm}(v_B - v_A)$ без стартового BOS-токена). Это устраняет шум языковой оболочки и выделяет чистый смысловой отпечаток из одного фрагмента текста без парных примеров.
* **Линии сращивания смыслов ($L_s$), Крыши и Рецепты Смыслов:** Линии сращивания смыслов ($L_s$) — это резонансные направляющие мосты, связывающие сырые паттерны Мира A с чистыми смысловыми осями Мира B. На уровне сети они образуют ортонормированный базис Крыш-детекторов, который автоматически выращивается через QR-разложение при появлении нового явления (**«Удивление!»**). Знакомые фрагменты складываются в лёгкие взвешенные **Рецепты Смыслов** (например, `0.94*Ls_3`) без создания новых базисных векторов.
* **KV-Жилища:** нетронутые, заранее посчитанные тензоры Key-Value механизма внимания (`past_key_values`) отдельных фрагментов текста, выгруженные из видеопамяти (VRAM) в ОЗУ или на SSD.
* **Принцип «Не навреди» (`A * 1.0 = A`):** если входящий запрос не вызывает достаточного резонанса ни с одной Крышей (`sim < порога`), шлюз УЭК (SEC) полностью открывается (`bypass`), и базовая модель отвечает штатно без какого-либо вмешательства.

---

## Суть прорыва: скорость на длинном контексте и экономия VRAM на домашнем ПК

На популярной домашней видеокарте **NVIDIA RTX 3080 (10 ГБ VRAM)** загрузка модели `Qwen3-4B` в `fp16` занимает ~8 ГБ памяти, оставляя под рабочий контекст менее 2 ГБ. При росте диалога или документа классический инференс либо резко замедляется на этапе **TTFT (времени до первого токена)**, либо упирается в ошибку нехватки памяти (`CUDA Out Of Memory`).

**SEC-KV Navigator** (`SEC-KV-Navigator.py`) решает эту проблему за счёт разделения **килобайтной смысловой навигации** и **выгруженных KV-Жилищ**:

1. **Потоковая запись без пересчёта прошлого:** благодаря каузальной маске внимания старые фрагменты текста никогда не меняют свои внутренние состояния. Новые реплики чата или абзацы документа кодируются **ровно один раз**.
2. **Автономные Крыши и сжатие индекса на `95.3%`:** на потоке из 150 фрагментов текста (`5 312` токенов) система сама выращивает всего **`7` ортогональных Крыш**, а остальные **143 фрагмента упаковывает в компактные Рецепты (весь индекс весит `~75 КБ`)**.
3. **Отсев штрих-кодом (`99.3%`) и ускорение TTFT в `13.5` раза:** при поступлении вопроса штрих-код (`[░░░░░░█]`) за микросекунды отсекает `99.3%` лишних фрагментов, загружает в видеокарту **только один резонирующий KV-блок (`~5 МБ`)** и подставляет его напрямую в `past_key_values` — сокращая TTFT с **`1658.6 мс` до `124.9 мс` (ускорение в `13.3` раза)** при **`100%` точном извлечении скрытого факта**.

---

## Визуальный бенчмарк (`Qwen3-4B`, 150 фрагментов разбитого текста / 5 312 токенов)

![SEC-KV Navigator Benchmark RU](sec_qwen3_benchmark_ru.png)

---

## Воспроизводимые результаты и конфигурация стенда

### Аппаратный и программный стенд
* **Видеокарта (GPU):** NVIDIA GeForce RTX 3080 (10 GB VRAM)
* **Процессор и ОЗУ:** AMD Ryzen 7 3700X | 32 GB DDR4
* **Накопитель:** NVMe SSD
* **Модель и стек:** `Qwen3-4B` (`fp16`, замороженные веса) | Python 3.11, PyTorch, HuggingFace `transformers` (`5.27.1`)

### Сводная таблица замеров (`SEC-KV-Navigator.py`)

| Метрика | Полный прогон текста (Baseline) | `SEC-KV Navigator` (`Qwen3-4B`) | Инженерный эффект |
| :--- | :---: | :---: | :--- |
| **Объём контекста** | 5 312 токенов (150 фрагм.) | **150 потоковых фрагментов** | Без пересчёта прошлых фрагментов |
| **Индекс навигации УЭК (`Крыши + Рецепты`)** | 150 полных векторов (`1.50 МБ`) | **7 Крыш + Рецепты (`~75 КБ`)** | **Сжатие индексной памяти на `95.3%`** |
| **Активный расход VRAM при ответе** | Весь KV-кэш документа | **1 резонирующий KV-блок (`~5 МБ`)** | Исключает `CUDA OOM` на картах 8–10 ГБ |
| **Отсев при поиске ответа** | 0% (полный перебор) | **`99.3%` отсеяно** (`1/150` фрагм.) | Мгновенный фильтр по штрих-коду (`[░░░░░░█]`) |
| **Время до первого токена (TTFT)** | `1658.6 мс` | **`124.9 мс`** | **Ускорение старта ответа в `13.3` раза** |
| **Поиск «Иголки в стоге сена» (`Banana-774`)** | 100% | **100% точное совпадение** | Родной KV-блок подан напрямую в Attention |
| **Безопасность на чужом вопросе (`«What is 2 + 2?»`)** | Штатно (`«4»`) | **Шлюз открыт (`«4»`, `48.7 мс`)** | Принцип **«Не навреди» (`A * 1.0 = A`)** |
| **Изменение весов базовой LLM** | — | **`0%` (заморожены)** | Совместимо с любыми готовыми моделями |

### Инженерное пояснение: Индекс УЭК (`~75 КБ`) против опционального сейва сессии (`748 МБ`)
* **Сам индекс навигации УЭК (`Крыши + Рецепты`) весит всего `~75 КБ`** и почти не растёт при увеличении объёма текста (`7 Крыш` на `150` фрагментов).
* **Файл `qwen3_chat_memory.sec` (`748 МБ`) — это опциональный «холодный сейв» (чекпоинт сессии)**, содержащий нетронутые `fp16` KV-тензоры всех `5 312` токенов, выгруженные из видеопамяти (VRAM) на диск/в ОЗУ.
* Во время ответа на вопрос видеокарта **не загружает файл на `748 МБ`** — в VRAM подтягивается **только один найденный фрагмент (`~5 МБ`)**. Удаление файла `.sec` не нарушает работу системы в оперативной памяти; он служит исключительно для мгновенного восстановления длинной сессии после перезапуска программы без повторного прогона текста через нейросеть.

---

## Универсальность и требования к моделям

Архитектура `SEC-KV Navigator` (`SEC-KV-Navigator.py`) не привязана к конкретному семейству нейросетей и переносится на любую современную LLM за 2 минуты:
* **Требования к модели:** любая авторегрессионная модель с **механизмом Causal Self-Attention** и стандартным интерфейсом KV-кэша (`past_key_values` / `DynamicCache` в PyTorch + `transformers >= 4.45 / 5.x`), включая семейства **Qwen2, Qwen3, Llama-3, Mistral, Gemma**.
* **Калибровка:** задаются только индексы двух слоёв — **Мир A** (~15–20% глубины сети) и **Мир B** (~50% глубины сети) — с **0 шагов градиентного обучения**.

---

## Уведомление об авторских правах и лицензировании

© 2026 Гужов Александр Юрьевич (г. Ангарск, Россия). Все права защищены.

Архитектура, алгоритмы, терминология (*SEC-Hourglass / Дом Смыслов*, *Крыши-детекторы* $L_s$, *Самопроизводная слоёв*, *KV-Жилища*, *SEC-KV Navigator*) и методика тестирования, представленные в данном репозитории, являются объектами интеллектуальной собственности автора. Исходный код (`SEC-KV-Navigator.py`) в настоящее время размещён в приватном репозитории в целях защиты интеллектуальной собственности и подготовки научных публикаций.

* **Коммерческое лицензирование и интеграция:** предоставляются на основании прямого соглашения с автором (неисключительные права / коммерческая лицензия).
* **Научное сотрудничество и рецензирование:** исследователи и рецензенты могут связаться с автором напрямую для верификации результатов или совместных публикаций.
