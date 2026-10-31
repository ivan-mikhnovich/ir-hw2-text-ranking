# ДЗ 2. Текстовое ранжирование

Автор: **Иван Михнович**. Kaggle: [ivanmikhnovich](https://www.kaggle.com/ivanmikhnovich).

Публичный nDCG@10 — **0.61830**, сабмишн **57851563**, статус `COMPLETE`.
Приватная оценка пока скрыта.
[Соревнование](https://www.kaggle.com/competitions/text-ranking-homework-vk-ir-hse-fall-2026).

## Запуск

Нужны Linux, Python 3.12 и данные соревнования. В `DATA_DIR` достаточно трёх файлов:

- `vkmarco-docs.tsv` — документы: `DocumentId`, `URL`, `Title`, `Body`, без заголовка, через табуляцию;
- `vkmarco-doceval-queries.tsv` — тестовые запросы: `QueryId`, `QueryText`, без заголовка, через табуляцию;
- `objects.csv` — все пары кандидатов с заголовком `ObjectId,QueryId,DocumentId`.

Из каталога распакованного архива:

```bash
python3.12 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
./solution.py --submission_file=submission.csv DATA_DIR
```

Обучающие запросы, разметка и кэши для этого запуска не нужны.
Результат — CSV `ObjectId,Score` для всех 50 353 объектов в исходном порядке.
Чем больше скор, тем выше документ внутри своего запроса.

Ожидаемый SHA-256 файла `submission.csv` (эталон — `submission-magnum.csv`):

```text
1321908cbf718c584a3614561915434d5c0a729a6238a85e587c161b2b50ac84
```

## Метод

Итоговый скор — среднее двух собственных BM25F-скоров по заголовку и телу,
нормированных на `(k1 + 1) * sum(IDF(unique_known_query_terms))`.
Первый канал использует исходные слова и частотное исправление запроса по корпусу,
второй — русский Snowball-стемминг исходного запроса. URL не используется.

Холодный запуск из архива занял **140.50 с**, пик RSS — **2 594 668 KiB**:
AMD Ryzen 9 5950X, Linux x86-64, Python 3.12.14, новое окружение из
`requirements.txt`, без обучающих файлов и кэшей. CSV побайтово совпал с эталоном.

[Подробный отчёт: формулы, параметры, эксперименты и ограничения](https://github.com/ivan-mikhnovich/ir-hw2-text-ranking/blob/master/REPORT.md).
В исходном репозитории `make archive` создаёт `hw2_Mikhnovich.zip`:
только `solution.py`, `requirements.txt` и этот `README.md`, без данных и отчёта.

[Исходные условия задания](https://github.com/RuslanAllayarov/ir-course-hse-2026/tree/main/homeworks/hw2-text-ranking).
