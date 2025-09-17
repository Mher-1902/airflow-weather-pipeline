import os
import psycopg2
from sqlalchemy.engine import make_url
from api_request import fetch_open_meteo_last_3_days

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
    print('Connecting to PostgreSQL database...')
    try:
        conn = psycopg2.connect(**_conn_kwargs())
        return conn
    except psycopg2.Error as e:
        print(f'Database connection failed: {e}')
        return None

def insert_or_update_data(conn, data):
    cur = conn.cursor()
    row = [data.get(col) for col in COLUMNS]

    placeholders = ','.join(['%s'] * len(COLUMNS))
    update_set = ', '.join([f"{col} = EXCLUDED.{col}" for col in COLUMNS if col != "time"])
    sql = f"""
    INSERT INTO yerevan_weather_expanded ({', '.join(COLUMNS)})
    VALUES ({placeholders})
    ON CONFLICT (time) DO UPDATE SET {update_set};
    """

    try:
        cur.execute(sql, row)
        conn.commit()
        print(f"Inserted/Updated data for {data.get('time')}")
    except psycopg2.Error as e:
        print(f"Error inserting/updating data for {data.get('time')}: {e}")
    finally:
        cur.close()

def main():
    conn = connect_to_db()
    if not conn:
        return

    # Fetch last 3 days including today (or yesterday if today not available)
    historical_rows = fetch_open_meteo_last_3_days()  # keep all rows, even with None

    for row_dict in historical_rows:
        insert_or_update_data(conn, row_dict)

    conn.close()
    print("All data inserted/updated successfully!")

if __name__ == "__main__":
    main()
