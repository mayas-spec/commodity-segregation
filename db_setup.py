"""
db_setup.py
Loads the commodity prices CSV into MySQL and creates analytical views.
Run once: python3.11 db_setup.py
"""
import os
import pandas as pd
import pymysql
from dotenv import load_dotenv

load_dotenv()

DB_CONFIG = {
    "host":     os.getenv("MYSQL_HOST", "localhost"),
    "port":     int(os.getenv("MYSQL_PORT", 3306)),
    "user":     os.getenv("MYSQL_USER", "root"),
    "password": os.getenv("MYSQL_PASSWORD", ""),
    "charset":  "utf8mb4",
}

DB_NAME   = os.getenv("MYSQL_DATABASE", "commodity_segmentation")
BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "Commodity prices _04.11.25.csv")


def get_conn(with_db=True):
    cfg = DB_CONFIG.copy()
    if with_db:
        cfg["database"] = DB_NAME
    return pymysql.connect(**cfg)


def setup_database():
    # ── 1. Create database ────────────────────────────────────────────────────
    conn = get_conn(with_db=False)
    with conn.cursor() as cur:
        cur.execute(f"CREATE DATABASE IF NOT EXISTS `{DB_NAME}` CHARACTER SET utf8mb4;")
    conn.close()
    print(f"[✓] Database '{DB_NAME}' ready.")

    # ── 2. Load CSV ───────────────────────────────────────────────────────────
    df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    df = df.rename(columns={"_geolocation": "geolocation", "type": "price_type"})
    df["price"]      = pd.to_numeric(df["price"], errors="coerce")
    df["market_day"] = pd.to_datetime(df["market_day"], errors="coerce")
    df["year"]       = pd.to_numeric(df["year"],  errors="coerce")
    df["month"]      = pd.to_numeric(df["month"], errors="coerce")
    df["week"]       = pd.to_numeric(df["week"],  errors="coerce")
    df = df.dropna(subset=["price"])
    print(f"[✓] CSV loaded: {len(df):,} rows.")

    # ── 3. Write raw table ────────────────────────────────────────────────────
    conn = get_conn()
    with conn.cursor() as cur:
        cur.execute("DROP TABLE IF EXISTS commodity_prices;")
        cur.execute("""
            CREATE TABLE commodity_prices (
                id           INT AUTO_INCREMENT PRIMARY KEY,
                region       VARCHAR(100),
                district     VARCHAR(150),
                date         VARCHAR(20),
                market       VARCHAR(150),
                source       VARCHAR(50),
                geolocation  VARCHAR(255),
                commodity    VARCHAR(150),
                price        DECIMAL(12,4),
                market_day   DATE,
                year         SMALLINT,
                month        TINYINT,
                week         TINYINT,
                price_type   VARCHAR(20),
                INDEX idx_market    (market),
                INDEX idx_region    (region),
                INDEX idx_commodity (commodity),
                INDEX idx_market_day(market_day)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
        """)
    conn.commit()

    # Replace NaN with None so MySQL receives NULL instead of nan
    def clean(v):
        if v is None:
            return None
        try:
            if pd.isna(v):
                return None
        except (TypeError, ValueError):
            pass
        return v

    # Batch insert
    rows = [
        (
            clean(r.region), clean(r.district), clean(r.date), clean(r.market),
            clean(r.source), clean(r.geolocation), clean(r.commodity), clean(r.price),
            r.market_day.date() if pd.notna(r.market_day) else None,
            int(r.year)  if pd.notna(r.year)  else None,
            int(r.month) if pd.notna(r.month) else None,
            int(r.week)  if pd.notna(r.week)  else None,
            clean(r.price_type),
        )
        for r in df.itertuples(index=False)
    ]
    sql = """INSERT INTO commodity_prices
             (region,district,date,market,source,geolocation,commodity,
              price,market_day,year,month,week,price_type)
             VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)"""
    with conn.cursor() as cur:
        cur.executemany(sql, rows)
    conn.commit()
    print(f"[✓] {len(rows):,} rows inserted into commodity_prices.")

    # ── 4. Create analytical views ────────────────────────────────────────────
    views = {
        "market_features": """
            SELECT
                market,
                region,
                district,
                COUNT(*)                                              AS num_records,
                COUNT(DISTINCT commodity)                             AS num_commodities,
                ROUND(AVG(price), 2)                                  AS avg_price,
                ROUND(STDDEV_POP(price), 2)                           AS price_std,
                ROUND(MIN(price), 2)                                  AS min_price,
                ROUND(MAX(price), 2)                                  AS max_price,
                ROUND(MAX(price) - MIN(price), 2)                     AS price_range,
                ROUND(AVG(CASE WHEN price_type='retail'    THEN price END), 2) AS avg_retail_price,
                ROUND(AVG(CASE WHEN price_type='wholesale' THEN price END), 2) AS avg_wholesale_price,
                COUNT(DISTINCT market_day)                            AS num_dates,
                COUNT(DISTINCT price_type)                            AS num_price_types
            FROM commodity_prices
            GROUP BY market, region, district
        """,
        "region_summary": """
            SELECT
                region,
                COUNT(DISTINCT market)    AS num_markets,
                COUNT(DISTINCT district)  AS num_districts,
                COUNT(DISTINCT commodity) AS num_commodities,
                ROUND(AVG(price), 2)      AS avg_price,
                ROUND(STDDEV_POP(price), 2) AS price_std,
                ROUND(MIN(price), 2)      AS min_price,
                ROUND(MAX(price), 2)      AS max_price,
                COUNT(*)                  AS total_records
            FROM commodity_prices
            GROUP BY region
            ORDER BY avg_price DESC
        """,
        "commodity_summary": """
            SELECT
                commodity,
                COUNT(DISTINCT market)    AS num_markets,
                COUNT(DISTINCT region)    AS num_regions,
                ROUND(AVG(price), 2)      AS avg_price,
                ROUND(STDDEV_POP(price), 2) AS price_std,
                ROUND(MIN(price), 2)      AS min_price,
                ROUND(MAX(price), 2)      AS max_price,
                ROUND(AVG(CASE WHEN price_type='retail'    THEN price END), 2) AS avg_retail,
                ROUND(AVG(CASE WHEN price_type='wholesale' THEN price END), 2) AS avg_wholesale
            FROM commodity_prices
            GROUP BY commodity
            ORDER BY avg_price DESC
        """,
        "price_trends": """
            SELECT
                market_day,
                region,
                market,
                commodity,
                price_type,
                ROUND(AVG(price), 2) AS avg_price
            FROM commodity_prices
            WHERE market_day IS NOT NULL
            GROUP BY market_day, region, market, commodity, price_type
            ORDER BY market_day
        """,
    }

    with conn.cursor() as cur:
        for name, body in views.items():
            cur.execute(f"DROP VIEW IF EXISTS {name};")
            cur.execute(f"CREATE VIEW {name} AS {body};")
    conn.commit()
    conn.close()
    print(f"[✓] {len(views)} views created: {', '.join(views)}")
    print("\n[✓] Database setup complete. Run: streamlit run app.py")


if __name__ == "__main__":
    setup_database()
