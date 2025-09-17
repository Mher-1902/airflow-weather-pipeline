# api-request/api_request.py
from datetime import datetime, timedelta
import requests

def fetch_open_meteo_last_3_days():
    """
    Fetch the last 3 full days of historical weather data from Open-Meteo.
    Automatically skips days with no data.
    """
    today = datetime.now().date()
    
    # Last 3 full days
    end_date = today - timedelta(days=1)
    start_date = end_date - timedelta(days=2)

    start_date_str = start_date.strftime("%Y-%m-%d")
    end_date_str = end_date.strftime("%Y-%m-%d")

    url = (
        f"https://archive-api.open-meteo.com/v1/archive?"
        f"latitude=40.181&longitude=44.514&start_date={start_date_str}&end_date={end_date_str}&"
        f"daily=temperature_2m_max,temperature_2m_min,precipitation_sum,"
        f"rain_sum,snowfall_sum,windspeed_10m_max,windgusts_10m_max,"
        f"winddirection_10m_dominant,shortwave_radiation_sum,weathercode&timezone=Asia/Yerevan"
    )

    print(f"Fetching data from {start_date_str} to {end_date_str}...")
    response = requests.get(url)
    response.raise_for_status()
    data = response.json()

    daily_data = data.get("daily", {})
    filtered_rows = []

    for i in range(len(daily_data.get("time", []))):
        row = {col: daily_data[col][i] for col in daily_data}
        # Only keep rows where at least one value is not None
        if any(row[col] is not None for col in daily_data if col != "time"):
            filtered_rows.append(row)

    print(f"Fetched {len(filtered_rows)} rows.")
    return filtered_rows
