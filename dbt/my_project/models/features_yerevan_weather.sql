{{ config(
    materialized='incremental',
    unique_key='time'
) }}

with base as (
    select
        time,
        temperature_2m_max,
        temperature_2m_min,
        precipitation_sum,
        cast(round((temperature_2m_max + temperature_2m_min) / 2.0, 2) as numeric(10,2)) as temperature_2m_avg,
        extract(doy from time) as day_of_year
    from {{ source('public', 'yerevan_weather_expanded') }}
    where time >= '2024-01-01'
)

select
    time,
    temperature_2m_max,
    temperature_2m_min,
    temperature_2m_avg,
    precipitation_sum,
    cast(round(
        avg(temperature_2m_max) over (
            order by time
            rows between 6 preceding and current row
        ), 2
    ) as numeric(10,2)) as temp_max_7d_avg,
    sin(2 * pi() * day_of_year / 365.0) as sin_day,
    cos(2 * pi() * day_of_year / 365.0) as cos_day,
    case when precipitation_sum > 0 then true else false end as rain_flag,
    case when precipitation_sum > 20 then true else false end as is_heavy_rain
from base
