# NYC Flights Delay

Aplicacion Flask para estimar `arr_delay`, es decir, el retraso de llegada en
minutos de vuelos que salieron de Nueva York en 2013.

## Contexto del proyecto

Esta carpeta usa el mismo contexto de la libreta
`Proyecto_Regresion_NYC_Flights_arr_delay.ipynb`.

El modelo publicado en `modelo_arr_delay_nyc_flights.joblib` corresponde al
mejor experimento de la libreta:

```text
ColumnTransformer -> MLPRegressor
```

Metricas principales de la libreta:

- R2 validacion cruzada: `0.8392`
- MAE validacion cruzada: `12.9342` minutos
- R2 test: `0.8377`
- MAE test: `13.2218` minutos

La interfaz muestra la prediccion multiplicada por `-1` para presentarla como
valor positivo cuando el modelo genera una salida negativa. En la API tambien se
devuelve `model_prediction_minutes`, que conserva la salida original del modelo.

## Variables usadas

- `dep_delay`: retraso de salida en minutos
- `month`: mes del vuelo
- `day`: dia del vuelo
- `carrier`: aerolinea
- `dest`: aeropuerto destino
- `distance`: distancia del vuelo en millas

## Ejecutar localmente

```bash
python -m pip install -r requirements.txt
python app.py
```

Despues abre:

```text
http://127.0.0.1:5001/
```

## Reentrenar modelo

```bash
python train_model.py
```

El script descarga el dataset original desde GitHub, toma una muestra
reproducible de 25,000 vuelos y guarda de nuevo
`modelo_arr_delay_nyc_flights.joblib`.

## API

`POST /api/predict`

```json
{
  "dep_delay": 8,
  "month": 7,
  "day": 15,
  "carrier": "B6",
  "dest": "LAX",
  "distance": 2475
}
```
