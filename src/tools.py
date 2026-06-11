import json
import sqlite3
from functools import lru_cache

import chromadb
from sentence_transformers import SentenceTransformer

from src.config import DB_PATH, CHROMA_DIR, CHROMA_COLLECTION, EMBEDDING_MODEL

SCHEMA_DESCRIPTION = """
ВАЖНО про LIKE с русскими словами:
Русские слова склоняются (школа → школы, школе, школу; объект → объекта, объекту).
Поэтому в LIKE используй КОРЕНЬ без окончания:
  WHERE full_name LIKE '%школ%'       — найдёт все формы
  WHERE full_name LIKE '%школа%'      — пропустит "школы", "школе"
  WHERE full_name LIKE '%газ%'        — газ, газопровод, газоснабжение
  WHERE work_name LIKE '%отделочн%'  — отделочные, отделочных

ВАЖНО про регистр кириллицы в SQLite:
- Функция LOWER() в SQLite НЕ работает с кириллицей (только с ASCII).
  LOWER('Челябинская') возвращает 'Челябинская' — без изменений.
- Поэтому НЕ оборачивай поля в LOWER() — это сломает поиск.
- Просто пиши шаблон точно как в данных. Регионы у нас с заглавной буквы:
  WHERE region LIKE '%Челяб%' 
  WHERE LOWER(region) LIKE '%челяб%'   ничего не найдёт
- Если не уверен в регистре — используй LIKE с коротким корнем и без LOWER:
  WHERE full_name LIKE '%школ%'

СЛОВАРЬ обыденной лексики → точные поля (используй БЕЗ переспрашивания):
  "сдача / сдаётся / сдают / ввод / введут в строй" → plan_vvod
  "когда закончат строить / окончание работ" → smr_end (для стадии СМР)
  "когда начнут строить / старт работ" → smr_start
  "проектирование / ПИР" → pir_start, pir_end
  "разрешительная документация / ИРД" → ird_start, ird_end
  "стадия / на каком этапе" → stad_oks
  "состояние / что сейчас происходит" → sost_oks
  "регион / область / край" → region
  "район / город / муниципалитет" → mun_obr
  "название / имя / наименование" → full_name
  "адрес / где находится" → address_oks
  "мощность / размер / объём (как характеристика)" → znach_tep + tep_oks

Таблица `objects` (реестр объектов капитального строительства из ИСУП):
  id_oks         INTEGER   -- внутренний ID объекта
  guid_oks       TEXT      -- GUID объекта
  cod_oks        TEXT      -- код объекта
  full_name      TEXT      -- полное наименование
  tip_oks        TEXT      -- тип ('Линейный объект' | 'ОКС, (за исключением линейных)')
  vid_stoi       TEXT      -- вид строительства
  f_name         TEXT      -- функциональное назначение
  sost_oks       TEXT      -- состояние объекта
  stad_oks       TEXT      -- стадия ('ПИР' | 'СМР' | 'ИРД' | 'Эксплуатация' и т.д.)
  sost_zem       TEXT      -- состояние земельного участка
  name_tep       TEXT      -- название мощностной характеристики (напр. 'Протяжённость', 'Этажность')
  znach_tep      TEXT      -- значение мощности
  tep_oks        TEXT      -- единица измерения мощности
  address_oks    TEXT      -- строительный адрес
  region         TEXT      -- субъект РФ ('Челябинская область')
  mun_obr        TEXT      -- муниципальное образование
  oktmo          TEXT      -- код ОКТМО
  lat, lon       REAL      -- координаты
  -- Сроки этапов (даты в ISO формате 'YYYY-MM-DD' — обычная текстовая
  -- сортировка ORDER BY работает корректно. Пользователю показывай в
  -- привычном виде DD.MM.YYYY):
  create_date    TEXT      -- дата создания записи в ИСУП
  zpo_start      TEXT      -- ЗПО (Заключение о соответствии) — дата начала
  zpo_end        TEXT      -- ЗПО — дата окончания
  ird_start      TEXT      -- ИРД (Исходно-разрешительная документация) — начало
  ird_end        TEXT      -- ИРД — окончание
  pir_start      TEXT      -- ПИР (Проектно-изыскательские работы) — начало
  pir_end        TEXT      -- ПИР — окончание
  smr_start      TEXT      -- СМР (Строительно-монтажные работы) — начало
  smr_end        TEXT      -- СМР — окончание
  plan_vvod      TEXT      -- ПЛАНОВЫЙ СРОК ВВОДА объекта в эксплуатацию
  -- Заказчик и ответственный:
  rol_org        TEXT      -- роль организации ('Заказчик', 'Подрядчик', ...)
  zak_inn        TEXT      -- ИНН заказчика
  zak_kpp        TEXT      -- КПП заказчика
  resp_mail      TEXT      -- email ответственного лица
  log            TEXT      -- логин ответственного

Таблица `works` (план/факт работ — только по объекту "Строительство школы в мкр 57"):
  num                 -- номер этапа работ
  work_name           -- наименование работы
  unit                -- единица измерения
  plan_volume         -- плановый объём
  plan_start          -- плановая дата начала
  plan_end            -- плановая дата окончания
  fact_volume         -- фактический объём
  fact_start          -- фактическая дата начала
  fact_end            -- фактическая дата окончания
  progress            -- процент выполнения (0..1)
  status              -- ('Завершен' | 'В процессе (в графике)' |
                          'В процессе (отставание)' | 'Не предусмотрено проектом' |
                          'Работы не начались')
  object_full_name    -- к какому объекту относится

Справочники (для проверки доменных значений и пояснений):
  dict_stages              -- (stage, state): все возможные стадии и их состояния
  dict_municipalities      -- (region, municipality, oktmo): муниципалитеты РФ
  dict_regions             -- (region): все субъекты РФ
  dict_land_states         -- (land_state): возможные состояния земельного участка
  dict_functional_purposes -- (level1, level2, level3, level4): иерархия функциональных назначений
  dict_org_roles           -- (role, description): возможные роли организаций
"""


def sql_query(query: str) -> str:
    """Выполнить SELECT-запрос на SQLite базе и вернуть результат.

    Возвращает JSON со структурой:
      {
        "total_rows": <int>,   точное число строк, удовлетворяющих запросу
        "returned_rows": <int>, сколько вернули (макс 50 — экономия токенов)
        "truncated": <bool>,    True если total > returned
        "rows": [...]           сами данные
      }
    Поле total_rows — авторитетный счётчик: при вопросе "сколько" LLM
    обязана брать его дословно, а не считать список на глаз.
    """
    q = query.strip().rstrip(";")
    lowered = q.lower()
    if not lowered.startswith("select") and not lowered.startswith("with"):
        return "Error: разрешены только SELECT / WITH запросы."
    try:
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row

        # точный счётчик через подзапрос (быстро, использует индексы)
        try:
            total = conn.execute(f"SELECT COUNT(*) FROM ({q})").fetchone()[0]
        except Exception:
            total = None  # не смогли посчитать — оставим None

        # сами строки, не более 50 (экономия контекста)
        rows = conn.execute(q).fetchmany(50)
        result_rows = [dict(r) for r in rows]
        conn.close()

        payload = {
            "total_rows": total if total is not None else len(result_rows),
            "returned_rows": len(result_rows),
            "truncated": total is not None and total > len(result_rows),
            "rows": result_rows,
        }
        return json.dumps(payload, ensure_ascii=False, default=str)
    except Exception as e:
        return f"SQL error: {e}"

#декоратор, чтобы не скачивать модель при каждом запуске
@lru_cache(maxsize=1)
def _embedder() -> SentenceTransformer:
    return SentenceTransformer(EMBEDDING_MODEL)

# кэшируем коллекцию Chroma
@lru_cache(maxsize=1)
def _collection():
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return client.get_collection(CHROMA_COLLECTION)


def vector_search(query: str, k: int = 5, where: dict | None = None) -> str:
    """Семантический поиск по карточкам объектов реестра.

    where — необязательный фильтр по metadata. Доступные ключи:
      region, municipality, stage, type
    Примеры:
      where={"region": "Челябинская область"}
      where={"stage": "СМР"}
    """
    try:
        # превращаем запрос в вектор
        emb = _embedder().encode([f"query: {query}"], normalize_embeddings=True).tolist()
        # ищем в Chroma (с опциональным фильтром по metadata)
        kwargs = {"query_embeddings": emb, "n_results": k}
        if where:
            kwargs["where"] = where
        res = _collection().query(**kwargs)
        hits = []
        # идем по спискам одновременно
        for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
            hits.append({"card": doc, "metadata": meta, "distance": round(dist, 4)})
        return json.dumps({"total_rows": len(hits), "rows": hits}, ensure_ascii=False)
    except Exception as e:
        return f"Vector search error: {e}"


TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "sql_query",
            "description": (
                "Выполнить SQL SELECT по структурированной базе объектов и работ. "
                "Используй для числовых, агрегатных и фильтрационных вопросов "
                "(сколько объектов, средний, по региону/стадии, какие отстают).\n\n"
                "Возвращает JSON: {total_rows, returned_rows, truncated, rows}. "
                "Для вопросов 'сколько' БЕРИ ЧИСЛО ИЗ total_rows, не считай rows на глаз.\n\n"
                f"СХЕМА БД:\n{SCHEMA_DESCRIPTION}"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Корректный SQLite SELECT запрос."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "vector_search",
            "description": (
                "Семантический поиск по текстовым карточкам объектов. "
                "Используй для смысловых запросов ('найди что-то про газ', "
                "'покажи объекты связанные с водой/детьми'), когда точные SQL-фильтры "
                "по name LIKE недостаточны. "
                "Можно сузить поиск через where: например для 'про газ в Магнитогорске' "
                "передай where={'municipality': 'г Магнитогорск'}. "
                "Доступные ключи where: region, municipality, stage, type."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Запрос на естественном языке."},
                    "k": {"type": "integer", "description": "Сколько результатов вернуть (1-10).", "default": 5},
                    "where": {
                        "type": "object",
                        "description": (
                            "Опциональный фильтр по metadata. Ключи: region, municipality, "
                            "stage, type. Примеры: {\"region\": \"Челябинская область\"}, "
                            "{\"stage\": \"СМР\"}, {\"type\": \"Линейный объект\"}."
                        ),
                    },
                },
                "required": ["query"],
            },
        },
    },
]


TOOLS = {
    "sql_query": lambda args: sql_query(args["query"]),
    "vector_search": lambda args: vector_search(
        args["query"], args.get("k", 5), args.get("where")
    ),
}
