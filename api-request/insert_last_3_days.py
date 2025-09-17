import os
import psycopg2
from datetime import datetime, timedelta
import requests
from sqlalchemy.engine import make_url

COLUMNS = [
    "time", "temperature_2m_max", "temperature_2m_min", "precipitation_sum",
    "rain_sum", "snowfall_sum", "windspeed_10m_max", "windgusts_10m_max",
    "winddirection_10m_dominant", "shortwave_radiation_sum", "weathercode"
]

def _conn_kwargs() -> dict:
    url = os.getenv("ANALYTICS_DB_URL")
    if not url:
        raise RuntimeError("ANALYTICS_DB_URL environment variable is required")
    parsed = make_url(url)
    required = {
        "host": parsed.host,
        "port": parsed.port or 5432,
        "dbname": parsed.database,
        "user": parsed.username,
        "password": parsed.password,
    }
    missing = [key for key, value in required.items() if value in (None, "")]
    if missing:
        raise RuntimeError(f"Missing fields in ANALYTICS_DB_URL: {', '.join(missing)}")
    return required


def connect_to_db():
    try:
        conn = psycopg2.connect(**_conn_kwargs())
        return conn
    except psycopg2.Error as e:
        print(f"DB connection error: {e}")
        return None

def insert_placeholders(conn, dates):
    cur = conn.cursor()
    for date_str in dates:
        cur.execute("""
            INSERT INTO yerevan_weather_expanded (time)
            VALUES (%s)
            ON CONFLICT (time) DO NOTHING;
        """, (date_str,))
    conn.commit()
    cur.close()
    print(f"Inserted placeholders for dates: {dates}")

def fetch_open_meteo_last_3_days():
    today = datetime.now().date()
    # Day before yesterday
    end_date = today - timedelta(days=2)
    start_date = end_date  # only that day

    start_date_str = start_date.strftime("%Y-%m-%d")
    end_date_str = end_date.strftime("%Y-%m-%d")

    url = (
        f"https://archive-api.open-meteo.com/v1/archive?"
        f"latitude=40.181&longitude=44.514&start_date={start_date_str}&end_date={end_date_str}&"
        f"daily=temperature_2m_max,temperature_2m_min,precipitation_sum,"
        f"rain_sum,snowfall_sum,windspeed_10m_max,windgusts_10m_max,"
        f"winddirection_10m_dominant,shortwave_radiation_sum,weathercode&timezone=Asia/Yerevan"
    )

    response = requests.get(url)
    response.raise_for_status()
    data = response.json()

    daily_data = data.get("daily", {})
    rows = []
    num_rows = len(daily_data.get("time", []))
    for i in range(num_rows):
        row = {col: daily_data[col][i] for col in daily_data}
        rows.append(row)
    return rows

def update_data(conn, row):
    cur = conn.cursor()
    set_clause = ", ".join([f"{col} = %s" for col in COLUMNS if col != "time"])
    values = [row.get(col) for col in COLUMNS if col != "time"]
    values.append(row.get("time"))

    sql = f"""
        UPDATE yerevan_weather_expanded
        SET {set_clause}
        WHERE time = %s;
    """
    cur.execute(sql, values)
    conn.commit()
    cur.close()
    print(f"Updated data for {row.get('time')}")

def main():
    conn = connect_to_db()
    if not conn:
        return

    # Step 1: insert placeholder for day before yesterday
    today = datetime.now().date()
    dates = [(today - timedelta(days=2)).strftime("%Y-%m-%d")]
    insert_placeholders(conn, dates)

    # Step 2: fetch Open-Meteo data for day before yesterday
    rows = fetch_open_meteo_last_3_days()

    # Step 3: update DB with actual values
    for row in rows:
        update_data(conn, row)

    conn.close()
    print("Done! Data for the day before yesterday is now in DB.")

if __name__ == "__main__":
    main()
