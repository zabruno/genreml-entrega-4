# GenreML · Aplicación

**Entrega 4 del Proyecto Integrador de Ciencia de Datos · UTN Facultad Regional Mendoza · 2026 · Grupo 5K10-02**

¿Se puede predecir el género musical de una pista por sus características de audio? GenreML reúne las entregas anteriores en un sitio con gráficos interactivos, un explorador de predicciones y una demo para probar el modelo.

- **[Abrir el sitio en GitHub Pages](https://zabruno.github.io/genreml-entrega-4/)**
- **[Probar el modelo en Streamlit](https://tp4-genreml-grupo2.streamlit.app/)**

Trabajo grupal de Clara Mazurán, Bruno Zaupa, Leandro Eraso, Matías Anselmi, Joaquín Funes y Lucía Varano.

## Qué podés hacer

- Recorrer el origen de las **89.741 pistas**, las hipótesis del análisis exploratorio y las decisiones de modelado.
- Explorar las predicciones para una muestra de **12.000 pistas**. Podés cambiar los ejes y filtrar por género o por tipo de resultado.
- Ajustar los **12 descriptores de audio** de una pista. La demo muestra los cinco géneros más probables y las probabilidades de diez familias.

El modelo es un **Random Forest de 100 árboles** que predice **113 géneros**. Las familias se construyeron con k-means sobre los perfiles medios de los géneros. La demo suma las probabilidades de los géneros que pertenecen a cada familia. En el test de esta versión, el género exacto obtuvo **0,2461 de F1 macro** y **28,89 % de accuracy**. En el objetivo de diez familias, la accuracy fue **55,74 %**. El sitio muestra el piso correspondiente a cada objetivo. [Métricas de la aplicación](artefactos/metadatos.json)

## Cómo está hecha

| Pieza | Implementación |
| --- | --- |
| Página | [`build_app.py`](build_app.py) genera [`docs/index.html`](docs/index.html) con Python, pandas, Altair y Vega-Lite. GitHub Pages publica `main` desde `/docs`. |
| Demo | [`app_streamlit.py`](app_streamlit.py) usa Streamlit y [`modelo_app.py`](modelo_app.py) para preprocesar los descriptores y ejecutar el bosque compacto con NumPy. |
| Modelo | [`entrenar.py`](entrenar.py) usa scikit-learn y validación agrupada para exportar el bosque, su preprocesamiento y las métricas. [`artefactos/`](artefactos/) incluye los archivos de esta versión. |
| Familias | [`familias/`](familias/) contiene la asignación de géneros a familias y sus tablas de validación. |

La página de esta cuenta incrusta el **Streamlit compartido del grupo** y ofrece un enlace directo para abrirlo en otra pestaña. Si Streamlit lo puso en reposo por inactividad, desde ese enlace se puede reactivar.

## Ejecución local

Con Python 3.12 y un entorno virtual activo, instalá las dependencias y abrí la demo:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app_streamlit.py
```

Para ver la página ya generada, ejecutá `python -m http.server 8000 --directory docs` y abrí `http://localhost:8000`. Los gráficos cargan Vega-Lite desde un CDN y los ejemplos de audio usan reproductores de Spotify.

Para regenerar la página, colocá en la raíz el CSV de Plata de la Entrega 1 o descargá la copia usada para esta versión:

```bash
curl -L "https://drive.usercontent.google.com/download?id=1peoa_CazOdTVAIDC10R1MJkikk6P-IVj&export=download&confirm=t" -o genreML_tracks_latest.csv
python build_app.py
```

El CSV queda fuera de Git. `python entrenar.py` sirve para reentrenar y exportar los artefactos. La demo conserva el bosque compartido, evaluado sobre 17.949 pistas. La partición que genera el script actual con el CSV disponible reserva 18.040 pistas; al reentrenar se recalculan las métricas. Si cambiás la fuente, revisá también los mapas de familias y las cifras del análisis histórico en `build_app.py`. La variable `STREAMLIT_URL` permite apuntar el iframe a otro despliegue.

## Entregas anteriores

- [Entrega 1 · Pipeline de datos en Airflow](https://github.com/zabruno/genreml-entrega-1)
- [Entrega 2 · Análisis exploratorio e hipótesis](https://github.com/zabruno/genreml-entrega-2)
- [Entrega 3 · Modelado y evaluación](https://github.com/zabruno/genreml-entrega-3)
