# Ombrio air quality data

Small air-quality and pollen tiles for the Ombrio weather app, published at https://azbenet.github.io/ombrio-data/.

Generated using Copernicus Atmosphere Monitoring Service information (CAMS global atmospheric
composition forecasts and CAMS European air quality forecasts, including pollen), CC BY 4.0. Neither the European
Commission nor ECMWF is responsible for any use that may be made of the Copernicus information
or data it contains.

A workflow runs once a day, downloads the latest forecasts from the Atmosphere Data Store and
writes the tiles (`tools/build_tiles.py` describes the format). Values are converted to µg/m³
and quantised (about 3.5 % steps); ozone, NO₂ and SO₂ in the global set are taken from the
lowest model level.
