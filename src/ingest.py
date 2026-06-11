import sqlite3
import pandas as pd
import chromadb
from sentence_transformers import SentenceTransformer

from src.config import (
    RAW_DIR, DB_PATH, CHROMA_DIR, CHROMA_COLLECTION,
    EMBEDDING_MODEL, DATA_DIR,
)

REGISTRY_FILE = "registry.xlsx"

REGISTRY_COLUMNS = [
    "id_oks", "guid_oks", "cod_oks", "full_name", "tip_oks",
    "vid_stoi", "f_name", "sost_oks", "stad_oks", "sost_zem",
    "name_tep", "znach_tep", "tep_oks", "address_oks", "_skip1",
    "region", "mun_obr", "oktmo", "lat", "lon",
    "create_date",
    "zpo_start", "zpo_end",
    "ird_start", "ird_end",
    "pir_start", "pir_end",
    "smr_start", "smr_end",
    "_skip2",
    "plan_vvod",
    "rol_org", "zak_inn", "zak_kpp",
    "resp_mail", "log",
]


DATE_COLUMNS = [
    "create_date",
    "zpo_start", "zpo_end",
    "ird_start", "ird_end",
    "pir_start", "pir_end",
    "smr_start", "smr_end",
    "plan_vvod",
]


def _to_iso_date(value):
    if not isinstance(value, str):
        return value
    s = value.strip()
    if len(s) != 10 or s[2] != "." or s[5] != ".":
        return s or None
    d, m, y = s[:2], s[3:5], s[6:]
    if not (d.isdigit() and m.isdigit() and y.isdigit()):
        return s
    return f"{y}-{m}-{d}"


def load_registry() -> pd.DataFrame:
    """Главный лист 'Шаблон' реестр объектов из ИСУП."""
    print("[ingest] reading registry.xlsx :: Шаблон ...")
    df = pd.read_excel(
        RAW_DIR / REGISTRY_FILE,
        sheet_name="Шаблон",
        skiprows=6,
        header=None,
        usecols=range(len(REGISTRY_COLUMNS)),
        names=REGISTRY_COLUMNS,
    )
    #очищаем данные для загрузки в базу 
    #удаляем все колонки _skip 
    df = df.drop(columns=[c for c in df.columns if c.startswith("_skip")])
    #удаляем строки где full_name пустой
    df = df.dropna(subset=["full_name"])
    df = df[df["full_name"].astype(str).str.strip() != ""]
    #перенумеровываем строки
    df = df.reset_index(drop=True)
    # даты из xlsx идут текстом 'DD.MM.YYYY', конвертируем в ISO 'YYYY-MM-DD'
    # чтобы текстовая сортировка ORDER BY работала корректно
    for col in DATE_COLUMNS:
        if col in df.columns:
            df[col] = df[col].map(_to_iso_date)
    print(f"[ingest] loaded {len(df)} objects with {len(df.columns)} columns")
    return df


def load_works_plan_fact() -> pd.DataFrame:
    """План/факт работ относим к школе мкр 57."""
    print("[ingest] reading works_plan_fact.xlsx ...")
    raw = pd.read_excel(
        RAW_DIR / "works_plan_fact.xlsx",
        sheet_name="Лист1",
        skiprows=4,
        header=None,
        names=["num", "pf", "work_name", "unit", "volume",
               "date_start", "date_end", "date_actual_end",
               "progress", "status"],
    )
    #удаляем пустые строки
    raw = raw.dropna(how="all") 
    #заполняем значение nan
    raw["work_name"] = raw["work_name"].ffill() 
    raw["num"] = raw["num"].ffill()
    plan = raw[raw["pf"] == "п"][["num", "work_name", "unit", "volume", "date_start", "date_end", "status"]] #заполняем план 
    fact = raw[raw["pf"] == "ф"][["num", "volume", "date_start", "date_end", "progress"]]
    #переименовываем чтобы избежать конфликта
    plan = plan.rename(columns={"volume": "plan_volume", "date_start": "plan_start", "date_end": "plan_end"}) 
    fact = fact.rename(columns={"volume": "fact_volume", "date_start": "fact_start", "date_end": "fact_end"})
    merged = plan.merge(fact, on="num", how="left") 
    #добавляем название проекта к которому относятся данные
    merged["object_full_name"] = "Строительство школы в мкр 57 (Челябинск)" 
    print(f"[ingest] loaded {len(merged)} work rows")
    return merged


def load_dictionaries() -> dict[str, pd.DataFrame]:
    """Справочники из registry.xlsx."""
    print("[ingest] reading dictionary sheets ...")
    dicts: dict[str, pd.DataFrame] = {} #создаем словарь (ключ - строка, значение - DataFrame)

    # стадии и состояния ОКС: col0=стадия, col1=состояние
    st = pd.read_excel(RAW_DIR / REGISTRY_FILE, sheet_name="Стадии и состояния ОКС",
                       header=None, usecols=[0, 1], names=["stage", "state"])
    st = st.dropna(subset=["stage"])
    dicts["dict_stages"] = st.reset_index(drop=True)

    # муниципалитеты (справочник)
    muni = pd.read_excel(RAW_DIR / REGISTRY_FILE, sheet_name="Муниципалитеты (справочник)",
                         header=0, names=["region", "municipality", "oktmo"])
    muni = muni.dropna(subset=["municipality"])
    dicts["dict_municipalities"] = muni.reset_index(drop=True)

    # Субъекты РФ
    reg = pd.read_excel(RAW_DIR / REGISTRY_FILE, sheet_name="Субъекты РФ (справочник)",
                        header=None, names=["region"])
    reg = reg.dropna()
    dicts["dict_regions"] = reg.reset_index(drop=True)

    # Состояние земельного участка
    land = pd.read_excel(RAW_DIR / REGISTRY_FILE, sheet_name="Состояние земельного участка пл",
                         header=None, names=["land_state"])
    land = land.dropna()
    dicts["dict_land_states"] = land.reset_index(drop=True)

    # Функциональные назначения — 4 уровня иерархии
    func = pd.read_excel(RAW_DIR / REGISTRY_FILE, sheet_name="Функциональные назначения",
                         header=None, names=["level1", "level2", "level3", "level4"])
    func = func.dropna(subset=["level4"])
    dicts["dict_functional_purposes"] = func.reset_index(drop=True)

    # Роли организации
    roles = pd.read_excel(RAW_DIR / REGISTRY_FILE, sheet_name="Роли организации",
                          header=0, usecols=[0, 1], names=["role", "description"])
    roles = roles.dropna(subset=["role"])
    dicts["dict_org_roles"] = roles.reset_index(drop=True)

    for name, df in dicts.items():
        print(f"[ingest]   {name}: {len(df)} rows")
    return dicts


def write_sqlite(registry: pd.DataFrame, works: pd.DataFrame,
                 dicts: dict[str, pd.DataFrame]) -> None:
    print(f"[ingest] writing SQLite -> {DB_PATH}")
    DATA_DIR.mkdir(parents=True, exist_ok=True) #создание папки
    conn = sqlite3.connect(DB_PATH)
    #сохранение в sql
    registry.to_sql("objects", conn, if_exists="replace", index=False)
    works.to_sql("works", conn, if_exists="replace", index=False)
    for name, df in dicts.items():
        df.to_sql(name, conn, if_exists="replace", index=False)
    #индексы для быстрого подсчета(на будущее)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_objects_region ON objects(region)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_objects_stage ON objects(stad_oks)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_objects_mun ON objects(mun_obr)")
    conn.commit()
    conn.close()


def build_card(row: pd.Series) -> str:
    """Текстовая карточка объекта для семантического поиска."""
    parts = [
        f"Объект: {row['full_name']}",
        f"Тип: {row['tip_oks']}" if pd.notna(row["tip_oks"]) else None, # если значение есть (не nan)
        f"Вид: {row['vid_stoi']}" if pd.notna(row["vid_stoi"]) else None,
        f"Функциональное назначение: {row['f_name']}" if pd.notna(row["f_name"]) else None,
        f"Стадия: {row['stad_oks']}" if pd.notna(row["stad_oks"]) else None,
        f"Состояние: {row['sost_oks']}" if pd.notna(row["sost_oks"]) else None,
        f"Регион: {row['region']}" if pd.notna(row["region"]) else None,
        f"Муниципалитет: {row['mun_obr']}" if pd.notna(row["mun_obr"]) else None,
        f"Адрес: {row['address_oks']}" if pd.notna(row["address_oks"]) else None,
        f"Мощность: {row['znach_tep']} {row['tep_oks']}" if pd.notna(row["znach_tep"]) else None,
        f"Плановый срок ввода: {row['plan_vvod']}" if pd.notna(row.get("plan_vvod")) else None,
        f"Срок СМР: {row['smr_start']} — {row['smr_end']}"
            if pd.notna(row.get("smr_start")) and pd.notna(row.get("smr_end")) else None,
    ]
    return ". ".join(p for p in parts if p)#склеиваем элементы через ._


def write_chroma(registry: pd.DataFrame) -> None:
    print(f"[ingest] building embeddings ({EMBEDDING_MODEL}) ...")
    model = SentenceTransformer(EMBEDDING_MODEL)
    cards = [build_card(r) for _, r in registry.iterrows()]
    #добавляем перед карточкой passage(требование модели: индексируем док-ты для базы)
    inputs = [f"passage: {c}" for c in cards]
    embeddings = model.encode(inputs, show_progress_bar=True, normalize_embeddings=True).tolist()

    print(f"[ingest] writing Chroma -> {CHROMA_DIR}")
    CHROMA_DIR.mkdir(parents=True, exist_ok=True) #создание папки 
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    try:
        #сносим старую коллекцию, чтобы при обновлении не было ошибки
        client.delete_collection(CHROMA_COLLECTION)
    except Exception:
        pass
    collection = client.create_collection(CHROMA_COLLECTION, metadata={"hnsw:space": "cosine"})
    collection.add(
        ids=[str(r["id_oks"]) if pd.notna(r["id_oks"]) else f"row_{i}"
             for i, r in registry.iterrows()],
        documents=cards,
        embeddings=embeddings,
        metadatas=[{
            "region": str(r["region"]) if pd.notna(r["region"]) else "",
            "municipality": str(r["mun_obr"]) if pd.notna(r["mun_obr"]) else "",
            "stage": str(r["stad_oks"]) if pd.notna(r["stad_oks"]) else "",
            "type": str(r["tip_oks"]) if pd.notna(r["tip_oks"]) else "",
        } for _, r in registry.iterrows()],
    )
    print(f"[ingest] indexed {collection.count()} cards")


def main() -> None:
    registry = load_registry()
    works = load_works_plan_fact()
    dicts = load_dictionaries()
    write_sqlite(registry, works, dicts)
    write_chroma(registry)
    print("[ingest] done")


if __name__ == "__main__":
    main()
