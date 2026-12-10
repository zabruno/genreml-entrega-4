"""build_app.py — genera docs/index.html, la página del TP4 (GenreML).

    python build_app.py

Toma el CSV que produce el pipeline de la Entrega 1 (plata), carga los artefactos del modelo de la Entrega 3
(si faltan o son viejos, corre entrenar.py con la misma semilla) y escribe una página única con gráficos de Altair.
Si los datos cambian, se corre de nuevo y la página se actualiza. «Probá el modelo» vive en Streamlit
(app_streamlit.py) y la página lo incrusta desde STREAMLIT_URL.

La historia de la página: de dónde salieron los datos, qué encontramos en ellos y cómo se llegó a que con 113 géneros el audio no
alcanza (el modelo confunde géneros casi idénticos). Por eso los géneros parecidos se agrupan en 10 géneros más amplios («géneros
agrupados», k-means sobre el perfil de audio de cada género) y el mismo modelo acierta mucho más. Género y género agrupado se
muestran y se miden siempre en paralelo.
"""
import html
import json
import os
import subprocess
import sys
from pathlib import Path
from string import Template

import altair as alt
import numpy as np
import pandas as pd

from modelo_app import COLOR_FAMILIA, FAMILIAS, MAPA_K10, etiqueta_familia

RAIZ = Path(__file__).parent
CSV = RAIZ / "genreML_tracks_latest.csv"            # la plata de la Entrega 1
ART = RAIZ / "artefactos"                            # lo que deja entrenar.py
SALIDA = RAIZ / "docs" / "index.html"                # GitHub Pages publica la carpeta /docs
STREAMLIT_URL = os.environ.get("STREAMLIT_URL", "https://tp4-genreml-grupo2.streamlit.app/")   # <- poner la URL real
FECHA_DATOS = "9 de Septiembre de 2026"   # <- poner la fecha del corte que bajó el pipeline
N_PUNTOS = 12_000                                    # canciones que se dibujan en «Explorá» (sorteo con semilla 42)
SEMILLA = 42
MAPA_K2, MAPA_K3 = "k-means k=2 (silhouette)", "k-means k=3"

# ---- Colores: cada uno significa una sola cosa en toda la página (y en Streamlit)
OSCURO = "#1d4e89"    # NIVEL GÉNERO: el modelo acertó el género exacto / resultado medido sobre los 113 géneros
AZUL = "#2a78d6"      # NIVEL GÉNERO AGRUPADO: el modelo acertó el género agrupado / resultado medido sobre los 10 géneros agrupados
NARANJA = "#d95926"   # el piso, el error, lo que queda afuera
GRIS = "#7a7974"      # referencias (medianas, azar)
CLARO = "#c9c7c1"     # neutro (lo que no se resalta)
TINTA = "#5b6770"     # columnas que entran al modelo
# cada género agrupado (k = 10) tiene su propio color, definido en modelo_app.COLOR_FAMILIA

NUM = ["duration_ms", "danceability", "energy", "loudness", "speechiness", "acousticness",
       "instrumentalness", "liveness", "valence", "tempo"]
CAT = ["key", "mode", "time_signature"]
ES_COL = {"duration_ms": "la duración", "danceability": "la bailabilidad", "energy": "la energía",
          "loudness": "el volumen", "speechiness": "la presencia de habla", "acousticness": "la acústica",
          "instrumentalness": "lo instrumental que es", "liveness": "el «en vivo»", "valence": "la positividad",
          "tempo": "el tempo", "key": "el tono", "mode": "el modo", "time_signature": "el compás"}
CORTO = {"duration_ms": "duración", "danceability": "bailabilidad", "energy": "energía", "loudness": "volumen",
         "speechiness": "habla", "acousticness": "acústica", "instrumentalness": "instrumental", "liveness": "en vivo",
         "valence": "positividad", "tempo": "tempo"}

# ---- Números de la Entrega 1 y 2 que no se recalculan acá (salidas de los notebooks)
BRONCE, MULTIGENERO, AUDIO_REPETIDO, AUDIO_DISTINTO, GRUPOS_REP = 114_000, 16_299, 9_284, 1_020, 260
ETA_COMBINADA = 0.483                                                       # H3: energy y loudness combinadas
H4_PASOS = [("Los 113 géneros", 0.073), ("Los 19 con ≥ 20 % fuera de 4/4", 0.054),
            ("Los 5 con más compases distintos", 0.045)]           # H4: η² de cada separación de poblaciones

# ---- Números del notebook de la Entrega 3 que no se recalculan acá (salidas de las celdas 43, 51, 69, 83, 102)
PISO_F1, PISO_ACC = 0.0002, 0.0104
COMPARACION = [("Random Forest", .2200, .0048, .2738), ("Gradient boosting", .2128, .0044, .2507),
               ("k vecinos", .1652, .0021, .1992), ("Regresión logística", .1458, .0031, .1961),
               ("Árbol de decisión", .1411, .0029, .1668), ("Piso (el género más frecuente)", PISO_F1, 0.0, PISO_ACC)]
ABLACION = [("Todas las columnas", 13, .2200, .0048), ("Sin time_signature (la elegida)", 12, .2182, .0038),
            ("Sin loudness", 12, .2123, .0039), ("Sin ambas", 11, .2083, .0044),
            ("Sin time_signature + 21 restas entre descriptores", 12, .2020, .0042)]
PERMUTACION = [("instrumentalness", .0722), ("acousticness", .0712), ("duration_ms", .0627), ("danceability", .0544),
               ("valence", .0503), ("energy", .0483), ("speechiness", .0420), ("loudness", .0386)]
SILHOUETTE = dict(zip(range(2, 11), [.340, .236, .241, .254, .204, .209, .210, .210, .193]))    # k = 2 a 10 (el notebook llega hasta 15)


def es(x, d=3):
    """Número con coma decimal."""
    return f"{x:.{d}f}".replace(".", ",")


def pc(x, d=0):
    """Porcentaje con coma decimal."""
    return f"{x * 100:.{d}f}".replace(".", ",") + " %"


def zona_eta2(v):
    """Zona del semáforo para η² (cortes 0,05 y 0,25, los de la Entrega 2)."""
    return "rojo" if v < 0.05 else "verde" if v > 0.25 else "amarillo"


def miles(n):
    return f"{int(n):,}".replace(",", ".")


def lista(xs):
    return ", ".join(xs[:-1]) + " y " + xs[-1]


def tabla(df):
    return '<div class="tabla">' + df.to_html(index=False, border=0, escape=True) + "</div>"


def numeros(items):
    """Tira de números grandes: [(valor, texto), ...]. Cada dato importante, a la vista."""
    return '<div class="nums">' + "".join(f'<div class="num"><span>{v}</span><p>{t}</p></div>' for v, t in items) + "</div>"


# ---------------------------------------------------------------- datos y artefactos
if not CSV.exists():
    raise FileNotFoundError(f"Falta {CSV.name}: es el CSV que produce el pipeline de la Entrega 1.")


def artefactos_vigentes():
    """Los artefactos tienen que traer las familias y el piso del test (los deja la versión actual de entrenar.py)."""
    if not (ART / "rangos.json").exists():
        return False
    m = json.loads((ART / "metadatos.json").read_text(encoding="utf-8"))
    return "familias_test" in m and "piso_test" in m


if not artefactos_vigentes():
    subprocess.run([sys.executable, str(RAIZ / "entrenar.py")], check=True, cwd=RAIZ)   # misma semilla (42)

df = pd.read_csv(CSV)
meta = json.loads((ART / "metadatos.json").read_text(encoding="utf-8"))
pred = pd.read_csv(ART / "predicciones.csv.gz")
reporte = pd.read_csv(ART / "reporte_clases.csv", index_col=0)
confusiones = pd.read_csv(ART / "confusiones.csv")
MAPAS = json.loads((FAMILIAS / "genreml_mapas_familias.json").read_text(encoding="utf-8"))["mapas"]
FAM = MAPAS[MAPA_K10]                                            # género -> código de familia (k = 10)
FAM_ETIQ = {g: etiqueta_familia(c) for g, c in FAM.items()}      # género -> nombre de la familia
fam_cv = pd.read_csv(FAMILIAS / "genreml_familias_cv.csv")      # validación cruzada de las familias (notebook, Parte 11)

N_GEN = df.track_genre.nunique()
conteo = df.track_genre.value_counts()
acc, top3, f1 = meta["accuracy_test"], meta["top3_test"], meta["f1_macro_test"]
piso_g = meta["piso_test"]
K10, K2 = meta["familias_test"]["k10"], meta["familias_test"]["k2"]
N_FAM = K10["clases"]
veces = round(acc * N_GEN)

# familias ordenadas por cantidad de géneros (el mismo orden en toda la página)
_n_gen_fam = pd.Series(FAM_ETIQ).value_counts()
ORDEN_FAM = _n_gen_fam.index.tolist()
RANGO_FAM = [COLOR_FAMILIA.get(f, GRIS) for f in ORDEN_FAM]
ESCALA_FAM = alt.Scale(domain=ORDEN_FAM, range=RANGO_FAM)

# qué dijo el modelo de cada canción, a nivel género y a nivel familia (la familia es la suma de las probabilidades de sus géneros)
pred["familia_real"] = pred.fam_real.map(etiqueta_familia)
pred["familia_pred"] = pred.fam_pred1.map(etiqueta_familia)
ESTADOS = ["Acertó el género", "Acertó sólo el género agrupado", "No acertó el género agrupado"]
pred["estado"] = np.where(pred.genero == pred.pred1, ESTADOS[0],
                          np.where(pred.fam_real == pred.fam_pred1, ESTADOS[1], ESTADOS[2]))
test = pred[pred.particion == "test"]
errores_g = test[test.genero != test.pred1]
p_vecino = float((errores_g.fam_real == errores_g.fam_pred1).mean())   # de los errores de género, cuántos caen en la familia correcta


def eta2(col):
    """Fracción de la varianza de la columna que explica el género (la medida de la Entrega 2)."""
    g = df.groupby("track_genre")[col]
    media = df[col].mean()
    return float((g.count() * (g.mean() - media) ** 2).sum() / ((df[col] - media) ** 2).sum())


eta = pd.DataFrame({"columna": NUM + CAT, "eta2": [eta2(c) for c in NUM + CAT]})
eta["uso"] = np.where(eta.columna == "time_signature", "Queda afuera", "Entra al modelo")
eta_orden = eta.sort_values("eta2", ascending=False)
mejores = [ES_COL[c] for c in eta_orden.columna[:3]]
eta_ts = float(eta.loc[eta.columna == "time_signature", "eta2"].iloc[0])
eta_en, eta_lo = float(eta.loc[eta.columna == "energy", "eta2"].iloc[0]), float(eta.loc[eta.columna == "loudness", "eta2"].iloc[0])
pearson, spearman = df.energy.corr(df.loudness), df.energy.corr(df.loudness, method="spearman")
share_44 = float((df.time_signature == 4).mean())

# perfil de audio de cada género (promedio del entrenamiento, tempo 0 = faltante) y su PCA: el plano donde viven las familias
_tr = df.merge(pred[["track_id", "particion"]], on="track_id")
_tr = _tr[_tr.particion == "entrenamiento"]
_X = _tr[NUM].copy()
_X.loc[_X.tempo == 0, "tempo"] = np.nan
perfiles = _X.groupby(_tr.track_genre).mean()
perfiles_z = (perfiles - perfiles.mean()) / perfiles.std(ddof=0)
_U, _S, _Vt = np.linalg.svd(perfiles_z.values, full_matrices=False)
var_gen = _S ** 2 / (_S ** 2).sum()
_col = {c: i for i, c in enumerate(NUM)}
if _Vt[0, _col["energy"]] < 0:           # el signo de una componente es arbitrario: lo fijamos para que energía (PC1) y positividad (PC2) crezcan
    _U[:, 0], _Vt[0] = -_U[:, 0], -_Vt[0]
if _Vt[1, _col["valence"]] < 0:
    _U[:, 1], _Vt[1] = -_U[:, 1], -_Vt[1]
cargas = pd.DataFrame(_Vt[:2].T, index=NUM, columns=["pc1", "pc2"])      # cuánto pesa cada columna en cada componente
plano = pd.DataFrame({"genero": perfiles.index, "pc1": _U[:, 0] * _S[0], "pc2": _U[:, 1] * _S[1]})
plano["familia"] = plano.genero.map(FAM_ETIQ)
plano["canciones"] = plano.genero.map(conteo)
_ng = plano.familia.value_counts()
ETIQ_FAM_N = [f"{f_} ({_ng[f_]} {'género' if _ng[f_] == 1 else 'géneros'})" for f_ in ORDEN_FAM]
plano["familia_n"] = plano.familia.map(dict(zip(ORDEN_FAM, ETIQ_FAM_N)))


def polos(pc_):
    """Qué columnas crecen y cuáles bajan a lo largo de una componente: ([las que más suben], [las que más bajan])."""
    c = cargas[pc_].sort_values()
    return [CORTO[k] for k in c.index[::-1][:3]], [CORTO[k] for k in c.index[:3]]


# F1 de cada género en el test y qué tan lejos queda el género más parecido (distancia entre perfiles estandarizados)
rep_f1 = reporte.drop(index=[i for i in reporte.index if i not in set(df.track_genre)], errors="ignore")["f1-score"].sort_values(ascending=False)
_D = np.sqrt(((perfiles_z.values[:, None, :] - perfiles_z.values[None, :, :]) ** 2).sum(-1))
np.fill_diagonal(_D, np.inf)
vecino = pd.DataFrame({"distancia": _D.min(1), "parecido": perfiles_z.index[_D.argmin(1)]}, index=perfiles_z.index)
f1_dist = pd.DataFrame({"genero": rep_f1.index, "f1": rep_f1.values}).join(vecino, on="genero")
f1_dist["canciones"] = f1_dist.genero.map(conteo)
rho_vecino = float(f1_dist.f1.corr(f1_dist.distancia, method="spearman"))


def rasgos_genero(g):
    """Los dos rasgos que más apartan a un género del promedio de los 113 (z del perfil)."""
    z = perfiles_z.loc[g]
    return " y ".join(f"{'más' if z[c] > 0 else 'menos'} {CORTO[c]}" for c in z.abs().sort_values(ascending=False).index[:2])


# canciones para escuchar: pares de géneros distintos que el modelo confunde (de cada género, la del test donde más seguro estuvo de la otra)
PARES_AUDIO = [("latin", "latino"), ("heavy-metal", "black-metal")]


def ejemplo(real, otro):
    t = pred[(pred.particion == "test") & (pred.genero == real)]
    for c in (t[t.pred1 == otro], t[(t.pred2 == otro) | (t.pred3 == otro)], t):
        if len(c):
            r = c.sort_values("p1", ascending=False).iloc[0]
            return {"id": r.track_id, "real": real, "dijo": r.pred1, "p": float(r.p1)}


EJEMPLOS = [[ejemplo(a, b), ejemplo(b, a)] for a, b in PARES_AUDIO if {a, b} <= set(df.track_genre)]


def rasgos(generos):
    """Los tres rasgos que más apartan a la familia del promedio de los géneros (z medio)."""
    z = perfiles_z.loc[generos].mean()
    return ", ".join(f"{'+' if z[c] > 0 else '−'}{CORTO[c]}" for c in z.abs().sort_values(ascending=False).index[:3])


# PCA de las canciones (sin usar el género): los ejes opcionales de «Explorá»
_A = df[NUM].copy()
_A.loc[_A.tempo == 0, "tempo"] = np.nan
_A = _A.fillna(_A.median())
_Zs = ((_A - _A.mean()) / _A.std(ddof=0)).values
_U2, _S2, _Vt2 = np.linalg.svd(_Zs, full_matrices=False)
var_can = _S2 ** 2 / (_S2 ** 2).sum()
pcs = _Zs @ _Vt2[:4].T

ex = df[["track_id"] + [c for c in NUM if c != "duration_ms"]].copy()
ex["duracion_min"] = df.duration_ms / 60000
for i in range(4):
    ex[f"pc{i + 1}"] = pcs[:, i]
for c in ["duracion_min", "loudness", "pc1", "pc2", "pc3", "pc4"]:       # los ejes recortan el 0,5 % más extremo de cada lado
    ex[c] = ex[c].clip(ex[c].quantile(0.005), ex[c].quantile(0.995))
ex = ex.merge(pred[["track_id", "genero", "familia_real", "familia_pred", "estado", "particion", "pred1", "pred2", "pred3", "p1", "fam_p1"]],
              on="track_id")
ex = ex.sample(N_PUNTOS, random_state=SEMILLA).drop(columns="track_id")
for c in ex.select_dtypes("float").columns:
    ex[c] = ex[c].round(3)
EJES = {"acousticness": "Acústica", "energy": "Energía", "danceability": "Bailabilidad", "valence": "Positividad",
        "speechiness": "Presencia de habla", "instrumentalness": "Instrumental", "liveness": "En vivo",
        "loudness": "Volumen (dB)", "tempo": "Tempo (BPM)", "duracion_min": "Duración (min)",
        **{f"pc{i + 1}": f"Componente principal {i + 1} ({pc(var_can[i])} de la variación)" for i in range(4)}}
COLOREAR = {"estado": "Resultado del modelo", "familia_real": "Género agrupado real", "familia_pred": "Género agrupado que dijo el modelo",
            "particion": "Partición (entrenamiento o test)"}
COLOR_ESTADO = dict(zip(ESTADOS, [OSCURO, AZUL, NARANJA]))
COLOR_PART = {"entrenamiento": "#9aa5b1", "test": "#2b2d42"}
LEYENDAS = {"estado": list(COLOR_ESTADO.items()),
            "familia_real": list(zip(ORDEN_FAM, RANGO_FAM)), "familia_pred": list(zip(ORDEN_FAM, RANGO_FAM)),
            "particion": list(COLOR_PART.items())}
DOM_COLOR = ESTADOS + ORDEN_FAM + list(COLOR_PART)
RAN_COLOR = list(COLOR_ESTADO.values()) + RANGO_FAM + list(COLOR_PART.values())

# ---------------------------------------------------------------- gráficos (Altair)
alt.data_transformers.disable_max_rows()


def _tema():
    return {"config": {
        "view": {"stroke": None}, "background": "#ffffff", "padding": 8,
        "font": "Source Sans 3, Segoe UI, Helvetica, Arial, sans-serif",
        "axis": {"domainColor": "#bbbbbb", "gridColor": "#ececec", "labelColor": "#555555", "labelFontSize": 13,
                 "tickColor": "#bbbbbb", "titleColor": "#555555", "titleFontSize": 13, "titleFontWeight": "normal"},
        "legend": {"labelColor": "#1a1a1a", "labelFontSize": 13, "titleColor": "#555555", "titleFontSize": 13},
        "title": {"anchor": "start", "fontSize": 16, "subtitleColor": "#555555", "subtitleFontSize": 13, "offset": 10}}}


if hasattr(alt, "theme"):                      # Altair >= 5.5
    alt.theme.register("tp4", enable=True)(_tema)
else:                                          # Altair 5.0–5.4
    alt.themes.register("tp4", _tema)
    alt.themes.enable("tp4")


def g_datos():
    """Datos · una barra por género, ordenadas por cantidad (sin agrupar); se desliza hacia el costado y un selector resalta uno."""
    d = conteo.rename_axis("genero").reset_index(name="canciones")
    d["puesto"] = np.arange(1, len(d) + 1)
    mediana = float(conteo.median())
    tope = float(conteo.max()) * 1.12
    p = alt.param(name="resaltar", value="(ninguno)", bind=alt.binding_select(
        options=["(ninguno)"] + sorted(conteo.index), name="Resaltar un género: ", element="#c-datos"))
    barras = alt.Chart(d).mark_bar().encode(
        x=alt.X("genero:N", sort=conteo.index.tolist(), title=None, axis=alt.Axis(labelAngle=-90, labelFontSize=11)),
        y=alt.Y("canciones:Q", title="Canciones", scale=alt.Scale(domain=[0, tope])),
        color=alt.condition(f"datum.genero == {p.name}", alt.value(OSCURO), alt.value("#a9b3be")),
        tooltip=[alt.Tooltip("genero:N", title="Género"), alt.Tooltip("canciones:Q", title="Canciones", format=","),
                 alt.Tooltip("puesto:Q", title="Puesto por tamaño")])
    linea = alt.Chart(pd.DataFrame({"m": [mediana]})).mark_rule(color=GRIS, strokeDash=[5, 4], strokeWidth=2).encode(y=alt.Y("m:Q", title="Canciones"))
    rotulo = alt.Chart(pd.DataFrame({"m": [mediana], "t": [f"mediana: {mediana:.0f} canciones por género"]})).mark_text(
        align="right", baseline="bottom", dy=-5, color=GRIS, fontSize=14).encode(y=alt.Y("m:Q", title="Canciones"), x=alt.value(1560), text="t:N")
    return alt.layer(barras, linea, rotulo).add_params(p).properties(
        width=max(1560, 14 * N_GEN), height=360,
        title=alt.TitleParams(f"{miles(len(df))} canciones en {N_GEN} géneros; el más chico tiene {conteo.min()} "
                              f"({conteo.idxmin()}) y el más grande {conteo.max()} ({conteo.idxmax()})", fontSize=18))


def g_embudo():
    """Datos · embudo: en cada paso, lo que quedó (centro) y lo que sacamos o dejamos afuera (a los costados), unidos por una silueta de embudo."""
    sacadas = BRONCE - len(df)
    pasos = [  # (rótulo, lo que quedó, lo que sacamos o queda afuera, clase del centro, nota)
        ("1 · Filas de la fuente original", BRONCE, 0, "quedo", "todas las filas"),
        ("2 · Canciones únicas (un género por canción)", len(df), sacadas, "quedo", f"sacamos {miles(sacadas)} filas: {miles(MULTIGENERO)} canciones figuraban con más de un género y nos quedamos con el primero"),
        ("3 · Con audio idéntico al de otra canción", AUDIO_REPETIDO, len(df) - AUDIO_REPETIDO, "ambigua", f"{miles(AUDIO_REPETIDO)} de las {miles(len(df))}; el resto no tiene copia exacta"),
        ("4 · Mismo audio, pero géneros distintos", AUDIO_DISTINTO, AUDIO_REPETIDO - AUDIO_DISTINTO, "ambigua", f"{miles(AUDIO_DISTINTO)} de las {miles(AUDIO_REPETIDO)}: dos etiquetas para la misma grabación"),
    ]
    rects, conect, textos = [], [], []
    M = BRONCE / 2
    for i, (rot, n, afuera, clase, nota) in enumerate(pasos):
        y0, y1 = i - 0.3, i + 0.3
        rects.append({"paso": i, "x0": -n / 2, "x1": n / 2, "y0": y0, "y1": y1, "tipo": "Lo que quedó" if clase == "quedo" else "Ambigua: se queda, pero el audio no la separa",
                      "n": n, "rot": rot, "detalle": nota})
        if afuera:
            lado = afuera / 2
            tipo = "Lo que sacamos" if i == 1 else "El resto de las canciones"
            # lo que queda afuera, repartido a los dos costados, hasta completar el ancho del paso anterior
            ancho_prev = pasos[i - 1][1]
            for sgn in (-1, 1):
                x_a, x_b = sgn * n / 2, sgn * (n / 2 + lado)
                rects.append({"paso": i, "x0": min(x_a, x_b), "x1": max(x_a, x_b), "y0": y0, "y1": y1, "tipo": tipo, "n": afuera, "rot": rot, "detalle": nota})
        if i < len(pasos) - 1:
            n2 = pasos[i + 1][1]
            for k, (xa, xb) in enumerate([(-n / 2, -n2 / 2), (n / 2, n2 / 2)]):
                pass
            poly = [(-n / 2, i + 0.3), (n / 2, i + 0.3), (n2 / 2, i + 0.7), (-n2 / 2, i + 0.7)]
            for j, (px, py) in enumerate(poly):
                conect.append({"id": i, "orden": j, "x": px, "y": py})
        textos.append({"paso": i, "x": M * 1.04, "n": miles(n), "corta": ["una fila por par canción–género", f"sacamos {miles(sacadas)} filas repetidas",
                                                                      f"de las {miles(len(df))}; el resto no tiene copia", f"de las {miles(AUDIO_REPETIDO)}: mismo audio, otro género"][i]})
    dr, dc, dt = pd.DataFrame(rects), pd.DataFrame(conect), pd.DataFrame(textos)
    tipos = ["Lo que quedó", "Lo que sacamos", "Ambigua: se queda, pero el audio no la separa", "El resto de las canciones"]
    colores = ["#7f8c99", "#f1b392", NARANJA, "#e6e3dc"]
    escala_y = alt.Scale(domain=[3.5, -0.5])
    y_axis = alt.Axis(values=[0, 1, 2, 3], labelLimit=400, labelFontSize=14, labelExpr="[" + ",".join(repr(p[0]) for p in pasos) + "][datum.value]", title=None, ticks=False, domain=False)
    silueta = alt.Chart(dc).mark_line(interpolate="linear-closed", filled=True, fill="#d9dde2", opacity=0.9, stroke=None).encode(
        x=alt.X("x:Q", axis=None, scale=alt.Scale(domain=[-BRONCE * 0.62, BRONCE * 0.95])), y=alt.Y("y:Q", scale=escala_y, axis=y_axis), detail="id:N", order="orden:Q")
    barras = alt.Chart(dr).mark_rect(stroke="white", strokeWidth=1.5).encode(
        x=alt.X("x0:Q", axis=None), x2="x1:Q", y=alt.Y("y0:Q", scale=escala_y, axis=y_axis), y2="y1:Q",
        color=alt.Color("tipo:N", scale=alt.Scale(domain=tipos, range=colores), legend=alt.Legend(title=None, orient="bottom", columns=2, labelLimit=420)),
        tooltip=[alt.Tooltip("rot:N", title="Paso"), alt.Tooltip("tipo:N", title=""), alt.Tooltip("n:Q", title="Filas / canciones", format=","), alt.Tooltip("detalle:N", title="Qué pasó")])
    cifras = alt.Chart(dt).mark_text(align="left", baseline="middle", fontSize=22, fontWeight="bold", color="#1a1a1a").encode(
        x=alt.X("x:Q"), y=alt.Y("paso:Q", scale=escala_y, axis=y_axis), text="n:N")
    cortas = alt.Chart(dt).mark_text(align="left", baseline="middle", dy=24, fontSize=14, color="#555555").encode(
        x=alt.X("x:Q"), y=alt.Y("paso:Q", scale=escala_y, axis=y_axis), text="corta:N")
    return alt.layer(silueta, barras, cifras, cortas).properties(
        width=880, height=420,
        title=alt.TitleParams(f"De {miles(BRONCE)} filas a {miles(AUDIO_DISTINTO)}: lo que sacamos, lo que quedó y lo que es ambiguo", fontSize=18))


def g_eta():
    """Lo que encontramos · η² de cada columna contra el género. Gris oscuro entra al modelo, naranja queda afuera."""
    base = alt.Chart(eta).encode(y=alt.Y("columna:N", sort=eta_orden.columna.tolist(), title=None),
                                 x=alt.X("eta2:Q", title="η²: parte de la variación de la columna que explica el género",
                                         scale=alt.Scale(domain=[0, 0.6])))
    barras = base.mark_bar(cornerRadiusEnd=4, height=18).encode(
        color=alt.Color("uso:N", scale=alt.Scale(domain=["Entra al modelo", "Queda afuera"], range=[TINTA, NARANJA]),
                        legend=alt.Legend(title=None, orient="bottom")),
        tooltip=[alt.Tooltip("columna:N", title="Columna"), alt.Tooltip("eta2:Q", title="η²", format=".3f"),
                 alt.Tooltip("uso:N", title="En el modelo")])
    numeros_ = base.mark_text(align="left", dx=5, fontSize=13).encode(text=alt.Text("eta2:Q", format=".3f"), color=alt.value("#1a1a1a"))
    return alt.layer(barras, numeros_).properties(
        width=640, height=330, title=alt.TitleParams("Cuánto separa cada columna a los géneros (0 = nada, 1 = lo determina)"))


def g_h4():
    """H4 (no se sostuvo) · el compás no separa géneros: 4/4 domina en casi todos, y el η² baja al achicar la población."""
    ct = pd.crosstab(df.track_genre, df.time_signature, normalize="index")
    otros = (1 - ct[4]).sort_values(ascending=False).head(12)
    filas = []
    for g in otros.index:
        filas += [(g, "4/4", ct.loc[g, 4], 0), (g, "3/4", ct.loc[g, 3], 1),
                  (g, "Otro (0, 1 o 5)", 1 - ct.loc[g, 4] - ct.loc[g, 3], 2)]
    d = pd.DataFrame(filas, columns=["genero", "compas", "parte", "orden"])
    cs = ["4/4", "3/4", "Otro (0, 1 o 5)"]
    izq = alt.Chart(d).mark_bar().encode(
        y=alt.Y("genero:N", sort=otros.index.tolist(), title=None),
        x=alt.X("parte:Q", stack="normalize", title="Parte de las canciones del género", axis=alt.Axis(format="%")),
        color=alt.Color("compas:N", sort=cs, scale=alt.Scale(domain=cs, range=[CLARO, "#f0a27e", NARANJA]),
                        legend=alt.Legend(title="Compás", orient="bottom")),
        order=alt.Order("orden:Q", sort="ascending"),
        tooltip=[alt.Tooltip("genero:N", title="Género"), alt.Tooltip("compas:N", title="Compás"), alt.Tooltip("parte:Q", title="Parte", format=".1%")]
    ).properties(width=330, height=300, title=alt.TitleParams(f"El 4/4 domina: es el {pc(share_44)} de todas las canciones"))
    s = pd.DataFrame(H4_PASOS, columns=["paso", "eta2"])
    bandas = pd.DataFrame({"a": [0, 0.05, 0.25], "b": [0.05, 0.25, 0.3], "zona": ["rojo", "amarillo", "verde"]})
    fondo = alt.Chart(bandas).mark_rect(opacity=0.35).encode(
        x=alt.X("a:Q", scale=alt.Scale(domain=[0, 0.3])), x2="b:Q",
        color=alt.Color("zona:N", scale=alt.Scale(domain=["rojo", "amarillo", "verde"], range=["#e8a09a", "#f3df8d", "#a9d6a9"]),
                        legend=alt.Legend(title="Semáforo de η²", orient="bottom")))
    b = alt.Chart(s).encode(y=alt.Y("paso:N", sort=s.paso.tolist(), title=None, axis=alt.Axis(labelLimit=300)),
                            x=alt.X("eta2:Q", title="η² del compás contra el género", scale=alt.Scale(domain=[0, 0.3])))
    barras = b.mark_bar(height=22, cornerRadiusEnd=4, color=TINTA)
    texto = b.mark_text(align="left", dx=5, fontSize=14).encode(text=alt.Text("eta2:Q", format=".3f"), color=alt.value("#1a1a1a"))
    der = alt.layer(fondo, barras, texto).properties(width=300, height=170, title=alt.TitleParams("Cuanto más se achica la población, menos señal"))
    return alt.hconcat(izq, der, spacing=30).resolve_scale(color="independent")


def g_comparacion():
    """Modelo · F1 macro (media y ± un desvío) de cada familia de modelos en validación cruzada; línea naranja = piso."""
    d = pd.DataFrame(COMPARACION, columns=["modelo", "media", "desvio", "accuracy"])
    d["lo"], d["hi"] = d.media - d.desvio, d.media + d.desvio
    escala = alt.Scale(domain=[0, 0.3])
    TITULO_X = "F1 macro en validación cruzada (media ± 1 desvío)"
    base = alt.Chart(d).encode(y=alt.Y("modelo:N", sort=d.modelo.tolist(), title=None))
    barra = base.mark_rule(strokeWidth=3, color=OSCURO).encode(x=alt.X("lo:Q", title=TITULO_X, scale=escala), x2="hi:Q")
    punto = base.mark_point(filled=True, size=110, color=OSCURO, opacity=1).encode(
        x=alt.X("media:Q", title=TITULO_X, scale=escala),
        tooltip=[alt.Tooltip("modelo:N", title="Modelo"), alt.Tooltip("media:Q", title="F1 macro", format=".4f"),
                 alt.Tooltip("desvio:Q", title="Desvío", format=".4f"), alt.Tooltip("accuracy:Q", title="Accuracy", format=".3f")])
    piso = alt.Chart(pd.DataFrame({"f": [PISO_F1]})).mark_rule(color=NARANJA, strokeDash=[5, 4], strokeWidth=2).encode(x=alt.X("f:Q", title=TITULO_X, scale=escala))
    return alt.layer(piso, barra, punto).properties(
        width=640, height=250, title=alt.TitleParams("El Random Forest gana por más que el desvío; la línea naranja es el piso"))


def g_confusiones():
    """Modelo · las confusiones más grandes: azul si los dos géneros son de la misma familia, naranja si no."""
    d = confusiones.head(12).copy()
    d["par"] = d.real + " → " + d.predicho
    d["relacion"] = np.where(d.real.map(FAM) == d.predicho.map(FAM), "Mismo género agrupado", "Otro género agrupado")
    d["familia_real"] = d.real.map(FAM_ETIQ)
    d["familia_pred"] = d.predicho.map(FAM_ETIQ)
    n_misma = int((d.relacion == "Mismo género agrupado").sum())
    base = alt.Chart(d).encode(y=alt.Y("par:N", sort=d.par.tolist(), title="Género real → lo que dijo el modelo", axis=alt.Axis(labelLimit=320)),
                               x=alt.X("errores:Q", title="Canciones del test confundidas", scale=alt.Scale(domain=[0, float(d.errores.max()) * 1.15])))
    barras = base.mark_bar(height=18, cornerRadiusEnd=4).encode(
        color=alt.Color("relacion:N", scale=alt.Scale(domain=["Mismo género agrupado", "Otro género agrupado"], range=[AZUL, NARANJA]),
                        legend=alt.Legend(title=None, orient="bottom")),
        tooltip=[alt.Tooltip("par:N", title="Confusión"), alt.Tooltip("errores:Q", title="Errores"),
                 alt.Tooltip("familia_real:N", title="Género agrupado del real"), alt.Tooltip("familia_pred:N", title="Género agrupado del predicho")])
    texto = base.mark_text(align="left", dx=5, fontSize=13).encode(text="errores:Q", color=alt.value("#1a1a1a"))
    return alt.layer(barras, texto).properties(
        width=620, height=300,
        title=alt.TitleParams(f"{n_misma} de las 12 confusiones más grandes son entre géneros que quedan en el mismo género agrupado"))


def g_cargas():
    """Cambio · qué hace el PCA: cuánto pesa cada columna de audio en cada eje (barras a la derecha suben, a la izquierda bajan)."""
    paneles = []
    for i, c in enumerate(["pc1", "pc2"]):
        d = cargas[c].rename("carga").rename_axis("columna").reset_index()
        d["nombre"] = d.columna.map(CORTO)
        d["sentido"] = np.where(d.carga >= 0, "Sube", "Baja")
        sube, baja = polos(c)
        paneles.append(alt.Chart(d).mark_bar(height=16, cornerRadiusEnd=3).encode(
            y=alt.Y("nombre:N", sort=alt.EncodingSortField("carga", order="descending"), title=None, axis=alt.Axis(labelFontSize=14)),
            x=alt.X("carga:Q", title="Peso de la columna en el eje", scale=alt.Scale(domain=[-0.6, 0.6])),
            color=alt.Color("sentido:N", scale=alt.Scale(domain=["Sube", "Baja"], range=[TINTA, "#d8c3a5"]), legend=alt.Legend(title="Al avanzar por el eje, la columna", orient="bottom", titleLimit=400)),
            tooltip=[alt.Tooltip("nombre:N", title="Columna"), alt.Tooltip("carga:Q", title="Peso", format="+.2f")]
        ).properties(width=420, height=320, title=alt.TitleParams(f"Eje {i + 1} ({pc(var_gen[i])} de la variación)", fontSize=18)))
    return alt.hconcat(*paneles, spacing=30).resolve_scale(color="shared")


def g_plano(con_color):
    """Cambio · los 113 géneros en el plano de las dos primeras componentes de su perfil; primero sin colores, después con los géneros agrupados."""
    s1, b1 = polos("pc1")
    s2, b2 = polos("pc2")
    x = alt.X("pc1:Q", title=f"Eje 1: de {b1[0]} (izquierda) a {s1[0]} (derecha)")
    y = alt.Y("pc2:Q", title=f"Eje 2: de {b2[0]} (abajo) a {s2[0]} (arriba)")
    tooltip = [alt.Tooltip("genero:N", title="Género"), alt.Tooltip("familia:N", title="Género agrupado"),
               alt.Tooltip("canciones:Q", title="Canciones (entrenamiento)", format=",")]
    tam = alt.Size("canciones:Q", legend=None, scale=alt.Scale(range=[40, 380]))
    if con_color:
        puntos = alt.Chart(plano).mark_circle(opacity=0.88, stroke="white", strokeWidth=0.8).encode(
            x=x, y=y, size=tam, color=alt.Color("familia_n:N", scale=alt.Scale(domain=ETIQ_FAM_N, range=RANGO_FAM), legend=alt.Legend(title="Género agrupado", orient="right", labelLimit=300, labelFontSize=14, symbolSize=160)), tooltip=tooltip)
        titulo = f"Los mismos {N_GEN} géneros, cortados en {N_FAM} géneros agrupados"
    else:
        puntos = alt.Chart(plano).mark_circle(opacity=0.8, stroke="white", strokeWidth=0.8, color="#7f8c99").encode(x=x, y=y, size=tam, tooltip=tooltip)
        titulo = f"Los {N_GEN} géneros forman una sola nube continua: no hay islas"
    return puntos.properties(width=840 if con_color else 880, height=580, title=alt.TitleParams(titulo, fontSize=22, subtitle=[
        "Cada punto es un género; su tamaño es la cantidad de canciones. Pasá el mouse para ver cuál es."]))


def g_f1clase():
    """Modelo · F1 de cada uno de los 113 géneros en el test, de mayor a menor."""
    d = f1_dist.copy()
    d = d.join(reporte[["precision", "recall", "support"]], on="genero")
    base = alt.Chart(d).encode(x=alt.X("genero:N", sort=d.genero.tolist(), title=None, axis=alt.Axis(labelAngle=-90, labelFontSize=11)),
                               y=alt.Y("f1:Q", title="F1 del género en el test", scale=alt.Scale(domain=[0, 0.9])))
    barras = base.mark_bar().encode(
        color=alt.value(OSCURO),
        tooltip=[alt.Tooltip("genero:N", title="Género"), alt.Tooltip("f1:Q", title="F1", format=".2f"), alt.Tooltip("precision:Q", title="Precisión", format=".2f"),
                 alt.Tooltip("recall:Q", title="Recall", format=".2f"), alt.Tooltip("support:Q", title="Canciones de test"),
                 alt.Tooltip("parecido:N", title="Género más parecido")])
    medio = alt.Chart(pd.DataFrame({"m": [float(d.f1.mean())]})).mark_rule(color=GRIS, strokeDash=[5, 4], strokeWidth=2).encode(y=alt.Y("m:Q"))
    rot = alt.Chart(pd.DataFrame({"m": [float(d.f1.mean())], "t": [f"promedio: {d.f1.mean():.2f} (es el F1 macro)"]})).mark_text(
        align="right", baseline="bottom", dy=-5, color=GRIS, fontSize=14).encode(y="m:Q", x=alt.value(1560), text="t:N")
    return alt.layer(barras, medio, rot).properties(
        width=max(1560, 14 * N_GEN), height=320,
        title=alt.TitleParams(f"El F1 va de {d.f1.max():.2f} ({d.genero.iloc[0]}) a {d.f1.min():.2f} ({d.genero.iloc[-1]}): {int((d.f1 < 0.15).sum())} de {N_GEN} géneros no llegan a 0,15", fontSize=18))


def g_f1dist():
    """Modelo · por qué: cuanto más lejos está el género más parecido, mejor lo reconoce el modelo."""
    d = f1_dist.copy()
    d["rasgos"] = d.genero.map(rasgos_genero)
    etiquetados = pd.concat([d.head(4), d.tail(3), d[d.genero.isin(["latin", "latino"])]]).drop_duplicates("genero")
    puntos = alt.Chart(d).mark_circle(size=80, opacity=0.75, color=OSCURO).encode(
        x=alt.X("distancia:Q", title="Qué tan lejos está el género más parecido (distancia entre perfiles de audio, escala logarítmica)", scale=alt.Scale(type="log", domain=[0.25, 12])),
        y=alt.Y("f1:Q", title="F1 del género en el test", scale=alt.Scale(domain=[0, 1])),
        tooltip=[alt.Tooltip("genero:N", title="Género"), alt.Tooltip("f1:Q", title="F1", format=".2f"),
                 alt.Tooltip("parecido:N", title="Género más parecido"), alt.Tooltip("distancia:Q", title="Distancia", format=".2f"),
                 alt.Tooltip("rasgos:N", title="Su perfil")])
    recta = puntos.transform_regression("distancia", "f1", method="log").mark_line(color="#1a1a1a", strokeWidth=2, strokeDash=[6, 4])
    nombres = alt.Chart(etiquetados).mark_text(align="left", dx=8, fontSize=13).encode(x=alt.X("distancia:Q", scale=alt.Scale(type="log", domain=[0.25, 12])), y=alt.Y("f1:Q", scale=alt.Scale(domain=[0, 1])), text="genero:N", color=alt.value("#1a1a1a"))
    izq_txt = alt.Chart(pd.DataFrame({"x": [0.27], "y": [0.97], "t": ["← vecino muy parecido: se pisan"]})).mark_text(
        align="left", fontSize=15, fontWeight="bold", color=NARANJA).encode(x=alt.X("x:Q", scale=alt.Scale(type="log", domain=[0.25, 12])), y=alt.Y("y:Q", scale=alt.Scale(domain=[0, 1])), text="t:N")
    der_txt = alt.Chart(pd.DataFrame({"x": [11.5], "y": [0.04], "t": ["vecino lejano: se distingue →"]})).mark_text(
        align="right", fontSize=15, fontWeight="bold", color=OSCURO).encode(x=alt.X("x:Q", scale=alt.Scale(type="log", domain=[0.25, 12])), y=alt.Y("y:Q", scale=alt.Scale(domain=[0, 1])), text="t:N")
    return alt.layer(puntos, recta, nombres, izq_txt, der_txt).properties(
        width=860, height=460,
        title=alt.TitleParams(f"Cuanto más se parece un género a otro, peor lo reconoce el modelo (correlación de Spearman {es(rho_vecino, 2)})", fontSize=18))


def g_silhouette():
    """Familias · silhouette de k-means sobre los 113 perfiles: gana k = 2 y después queda plano."""
    d = pd.DataFrame({"k": list(SILHOUETTE), "silhouette": list(SILHOUETTE.values())})
    d["rol"] = np.where(d.k == 2, "Lo que elige el silhouette (k = 2)", np.where(d.k == N_FAM, f"La que usamos (k = {N_FAM})", "Otros k"))
    roles = ["Lo que elige el silhouette (k = 2)", f"La que usamos (k = {N_FAM})", "Otros k"]
    base = alt.Chart(d).encode(x=alt.X("k:O", title="Cantidad de géneros agrupados (k)", axis=alt.Axis(labelAngle=0)),
                               y=alt.Y("silhouette:Q", title="Silhouette (1 = grupos nítidos)", scale=alt.Scale(domain=[0, 0.4])))
    linea = base.mark_line(color=CLARO, strokeWidth=2)
    puntos = base.mark_point(filled=True, size=130, opacity=1).encode(
        color=alt.Color("rol:N", scale=alt.Scale(domain=roles, range=[NARANJA, AZUL, GRIS]), legend=alt.Legend(title=None, orient="bottom", labelLimit=420)),
        tooltip=[alt.Tooltip("k:O", title="k"), alt.Tooltip("silhouette:Q", title="Silhouette", format=".3f")])
    texto = base.mark_text(dy=-14, fontSize=12).encode(text=alt.Text("silhouette:Q", format=".2f"), color=alt.value("#1a1a1a"))
    return alt.layer(linea, puntos, texto).properties(
        width=860, height=340,
        title=alt.TitleParams(f"El silhouette elige k = 2 ({es(SILHOUETTE[2], 2)}); de k = 3 en adelante queda plano, entre "
                              f"{es(min(v for k, v in SILHOUETTE.items() if k > 2), 2)} y {es(max(v for k, v in SILHOUETTE.items() if k > 2), 2)}"))


# k = 2 contra k = 10: cuántos géneros de cada familia de 10 caen en cada mitad
_c2 = pd.Series(MAPAS[MAPA_K2]).map(etiqueta_familia)
_c10 = pd.Series(FAM_ETIQ)
_cruce = pd.crosstab(_c10, _c2)
_k2_nombres = _cruce.columns.tolist()
_partidas = int(((_cruce > 0).sum(axis=1) == 2).sum())
_n_k2 = _c2.value_counts()


def g_calor():
    """Familias · mapa de calor: cuántos géneros de cada familia de k = 10 caen en cada grupo de k = 2."""
    filas = []
    for f in _cruce.index:
        for g in _k2_nombres:
            gs = sorted(h for h in _c10.index if _c10[h] == f and _c2[h] == g)
            filas.append((f, g, len(gs), ", ".join(gs[:8]) + ("…" if len(gs) > 8 else "") if gs else "—"))
    d = pd.DataFrame(filas, columns=["f10", "f2", "n", "generos"])
    d["f2_rot"] = d.f2 + " (" + d.f2.map(_n_k2).astype(str) + " géneros)"
    orden_cols = [g + f" ({_n_k2[g]} géneros)" for g in _k2_nombres]
    base = alt.Chart(d).encode(
        x=alt.X("f2_rot:N", sort=orden_cols, title=f"k = 2 (lo que elige el silhouette)", axis=alt.Axis(labelAngle=0, orient="top", labelLimit=240)),
        y=alt.Y("f10:N", sort=ORDEN_FAM, title=f"k = {N_FAM} (los géneros agrupados que usamos)", axis=alt.Axis(labelLimit=260)))
    celdas = base.mark_rect(stroke="white", strokeWidth=2).encode(
        color=alt.Color("n:Q", scale=alt.Scale(scheme="blues", domain=[0, float(d.n.max())]), legend=alt.Legend(title="Géneros", orient="right")),
        tooltip=[alt.Tooltip("f10:N", title=f"Género agrupado (k = {N_FAM})"), alt.Tooltip("f2:N", title="Grupo (k = 2)"),
                 alt.Tooltip("n:Q", title="Géneros"), alt.Tooltip("generos:N", title="Ejemplos")])
    texto = base.mark_text(fontSize=16, fontWeight="bold").encode(
        text=alt.Text("n:Q"), color=alt.condition(alt.datum.n > float(d.n.max()) * 0.55, alt.value("white"), alt.value("#1a1a1a")))
    return alt.layer(celdas, texto).properties(
        width=600, height=440,
        title=alt.TitleParams(f"k = 2 corta el degradé en {_n_k2.iloc[0]} y {_n_k2.iloc[1]} géneros; {_partidas} de los {N_FAM} géneros agrupados cruzan esa frontera"))


def _objetivos_cv():
    """Una fila por cantidad de clases (validación cruzada del notebook, modo jerárquico)."""
    filas = [("113 géneros", 113, fam_cv[(fam_cv.Objetivo == "Géneros (113)")].iloc[0])]
    for nombre, etiqueta, n in [(MAPA_K2, "2 géneros agrupados", 2), (MAPA_K3, "3 géneros agrupados", 3), (MAPA_K10, "10 géneros agrupados", 10), ("k-means k=20", "20 géneros agrupados", 20)]:
        filas.append((etiqueta, n, fam_cv[(fam_cv.Objetivo == nombre) & fam_cv.Modo.str.startswith("jer")].iloc[0]))
    return pd.DataFrame([{"objetivo": e, "clases": n, "modelo": r["Accuracy"], "piso": r["Accuracy piso"],
                          "f1": r["F1 macro"], "f1_piso": r["F1 piso"], "ganancia_f1": r["Ganancia sobre piso"]} for e, n, r in filas])


def g_k_acc():
    """Familias · por qué 10: accuracy contra su piso (izquierda) y ganancia de F1 macro sobre el piso (derecha), según la cantidad de clases."""
    d = _objetivos_cv()
    d["brecha"] = d.modelo - d.piso
    orden = d.objetivo.tolist()
    y = alt.Y("objetivo:N", sort=orden, title=None, axis=alt.Axis(labelLimit=200))
    largo = pd.concat([d.assign(serie="Piso", valor=d.piso), d.assign(serie="Modelo", valor=d.modelo)])
    largo["serie"] = np.where(largo.serie == "Piso", "Piso (lo más frecuente)", "Modelo")
    series = ["Piso (lo más frecuente)", "Modelo"]
    d["brecha_txt"] = [f"+{b * 100:.0f} pts" for b in d.brecha]
    ancla = alt.Chart(d).mark_rule(color=CLARO, strokeWidth=4).encode(y=y, x=alt.X("piso:Q", title="Accuracy en validación cruzada", axis=alt.Axis(format="%"),
                                                                                    scale=alt.Scale(domain=[0, 1])), x2="modelo:Q")
    puntos = alt.Chart(largo).mark_point(filled=True, size=140, opacity=1).encode(
        y=y, x=alt.X("valor:Q", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("serie:N", scale=alt.Scale(domain=series, range=[NARANJA, AZUL]), legend=alt.Legend(title=None, orient="bottom", columns=1)),
        tooltip=[alt.Tooltip("objetivo:N", title="Objetivo"), alt.Tooltip("serie:N", title=""), alt.Tooltip("valor:Q", title="Accuracy", format=".1%")])
    texto = alt.Chart(d).mark_text(align="left", dx=10, fontSize=13).encode(
        y=y, x=alt.X("modelo:Q"), text="brecha_txt:N", color=alt.value("#1a1a1a"))
    izq = alt.layer(ancla, puntos, texto).properties(width=410, height=320, title=alt.TitleParams(
        f"Con 2 géneros agrupados el piso ya acierta {pc(d.piso[1])}; con 10 pasa de {pc(d.piso[3])} a {pc(d.modelo[3])}"))
    mejor = d.loc[d.ganancia_f1.idxmax(), "objetivo"]
    d["rol"] = np.where(d.objetivo == "10 géneros agrupados", "Las que usamos", "Otras")
    b = alt.Chart(d).encode(y=alt.Y("objetivo:N", sort=orden, title=None, axis=alt.Axis(labelLimit=200)),
                            x=alt.X("ganancia_f1:Q", title="Cuánto sube el F1 macro sobre su piso", scale=alt.Scale(domain=[0, 0.7])))
    barras = b.mark_bar(height=22, cornerRadiusEnd=4).encode(
        color=alt.Color("rol:N", scale=alt.Scale(domain=["Las que usamos", "Otras"], range=[AZUL, CLARO]), legend=alt.Legend(title=None, orient="bottom")),
        tooltip=[alt.Tooltip("objetivo:N", title="Objetivo"), alt.Tooltip("f1:Q", title="F1 macro", format=".3f"),
                 alt.Tooltip("f1_piso:Q", title="F1 del piso", format=".3f"), alt.Tooltip("ganancia_f1:Q", title="Ganancia", format=".3f")])
    txt = b.mark_text(align="left", dx=5, fontSize=13).encode(text=alt.Text("ganancia_f1:Q", format=".2f"), color=alt.value("#1a1a1a"))
    der = alt.layer(barras, txt).properties(width=410, height=320, title=alt.TitleParams(f"El F1 macro gana más sobre su piso con {mejor}"))
    return alt.hconcat(izq, der, spacing=30).resolve_scale(color="independent")


def g_resultado():
    """Familias · géneros y familias lado a lado en el test: F1 macro (principal) y accuracy, contra su piso."""
    def panel(clave_g, clave_f, piso_g_, piso_f_, titulo, fmt, dominio):
        filas = [("113 géneros", "Piso", piso_g_), ("113 géneros", "Modelo con 113 géneros", clave_g),
                 (f"{N_FAM} géneros agrupados", "Piso", piso_f_), (f"{N_FAM} géneros agrupados", f"Modelo con {N_FAM} géneros agrupados", clave_f)]
        d = pd.DataFrame(filas, columns=["objetivo", "serie", "valor"])
        d["rol"] = np.where(d.serie == "Piso", "Piso", "Modelo")
        series = ["Piso", "Modelo con 113 géneros", f"Modelo con {N_FAM} géneros agrupados"]
        base = alt.Chart(d).encode(
            y=alt.Y("objetivo:N", sort=["113 géneros", f"{N_FAM} géneros agrupados"], title=None),
            yOffset=alt.YOffset("rol:N", sort=["Piso", "Modelo"]),
            x=alt.X("valor:Q", title=None, scale=alt.Scale(domain=dominio), axis=alt.Axis(format=fmt if fmt == "%" else ".1f")))
        barras = base.mark_bar(cornerRadiusEnd=4).encode(
            color=alt.Color("serie:N", scale=alt.Scale(domain=series, range=[NARANJA, OSCURO, AZUL]), legend=alt.Legend(title=None, orient="bottom", columns=3)),
            tooltip=[alt.Tooltip("objetivo:N", title="Objetivo"), alt.Tooltip("serie:N", title=""), alt.Tooltip("valor:Q", title="Valor", format=".4f")])
        txt = base.mark_text(align="left", dx=5, fontSize=14, fontWeight="bold").encode(
            text=alt.Text("valor:Q", format=".0%" if fmt == "%" else ".3f"), color=alt.value("#1a1a1a"))
        return alt.layer(barras, txt).properties(width=330, height=200, title=alt.TitleParams(titulo))
    izq = panel(f1, K10["f1_macro"], piso_g["f1_macro"], K10["f1_piso"], "F1 macro (la métrica principal)", ".3f", [0, 0.8])
    der = panel(acc, K10["accuracy"], piso_g["accuracy"], K10["accuracy_piso"], "Accuracy (la de referencia)", "%", [0, 0.8])
    return alt.hconcat(izq, der, spacing=30).resolve_scale(color="shared")


def g_topk():
    """Familias · dar k intentos: el género correcto (oscuro) o la familia correcta (azul) entre las k primeras respuestas; naranja = azar."""
    g = fam_cv[fam_cv.Objetivo == "Géneros (113)"].iloc[0]
    f = fam_cv[(fam_cv.Objetivo == MAPA_K10) & fam_cv.Modo.str.startswith("jer")].iloc[0]
    filas = []
    for k, col in [(1, "Accuracy"), (2, "Top-2"), (3, "Top-3")]:
        filas += [(k, "113 géneros", g[col]), (k, f"{N_FAM} géneros agrupados", f[col]), (k, f"Azar con 113 géneros", k / N_GEN), (k, f"Azar con {N_FAM} géneros agrupados", k / N_FAM)]
    d = pd.DataFrame(filas, columns=["k", "serie", "acierto"])
    series = ["113 géneros", f"{N_FAM} géneros agrupados", "Azar con 113 géneros", f"Azar con {N_FAM} géneros agrupados"]
    return alt.Chart(d).mark_line(point=alt.OverlayMarkDef(size=80, filled=True), strokeWidth=3).encode(
        x=alt.X("k:O", title="Respuestas permitidas (k)", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("acierto:Q", title="La correcta está entre las k primeras", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("serie:N", scale=alt.Scale(domain=series, range=[OSCURO, AZUL, NARANJA, "#efa27f"]), legend=alt.Legend(title=None, orient="bottom", columns=2)),
        strokeDash=alt.StrokeDash("serie:N", scale=alt.Scale(domain=series, range=[[1, 0], [1, 0], [5, 4], [2, 3]]), legend=None),
        tooltip=[alt.Tooltip("serie:N", title=""), alt.Tooltip("k:O", title="k"), alt.Tooltip("acierto:Q", title="Acierto", format=".1%")]
    ).properties(width=640, height=280, title=alt.TitleParams(
        f"Con 3 intentos: el género agrupado correcto aparece el {pc(f['Top-3'])} de las veces; el género, el {pc(g['Top-3'])}"))


_conf = pd.crosstab(test.familia_real, test.familia_pred)
_conf = _conf.reindex(index=ORDEN_FAM, columns=ORDEN_FAM, fill_value=0)
_recall = pd.Series(np.diag(_conf.values) / _conf.sum(axis=1).values, index=ORDEN_FAM)


def g_conf_fam():
    """Familias · matriz de confusión de las 10 familias en el test, por fila (de cada familia real, a dónde fue)."""
    d = _conf.stack().rename("n").reset_index()
    d.columns = ["real", "predicha", "n"]
    d["parte"] = d.n / d.groupby("real").n.transform("sum")
    base = alt.Chart(d).encode(
        x=alt.X("predicha:N", sort=ORDEN_FAM, title="Género agrupado que dijo el modelo", axis=alt.Axis(labelAngle=-40, labelLimit=170)),
        y=alt.Y("real:N", sort=ORDEN_FAM, title="Género agrupado real", axis=alt.Axis(labelLimit=230)))
    celdas = base.mark_rect(stroke="white", strokeWidth=1).encode(
        color=alt.Color("parte:Q", scale=alt.Scale(scheme="blues", domain=[0, 1]), legend=alt.Legend(title="Del género agrupado real", format="%")),
        tooltip=[alt.Tooltip("real:N", title="Género agrupado real"), alt.Tooltip("predicha:N", title="El modelo dijo"),
                 alt.Tooltip("n:Q", title="Canciones", format=","), alt.Tooltip("parte:Q", title="Del género agrupado real", format=".0%")])
    txt = base.mark_text(fontSize=11).encode(text=alt.Text("parte:Q", format=".0%"),
                                             color=alt.condition(alt.datum.parte > 0.45, alt.value("white"), alt.value("#1a1a1a")))
    return alt.layer(celdas, txt).properties(
        width=480, height=400,
        title=alt.TitleParams(f"Cada género agrupado se reconoce entre el {pc(_recall.min())} ({_recall.idxmin()}) y el {pc(_recall.max())} ({_recall.idxmax()}) de las veces"))


def g_explora():
    """Copa · el usuario elige los ejes (variables o componentes principales), qué ver en los puntos y cómo filtrar."""
    ejes = list(EJES)
    el = "#c-explora"
    p_x = alt.param(name="eje_x", value="pc1", bind=alt.binding_select(options=ejes, labels=[EJES[k] for k in ejes], name="Eje horizontal: ", element=el))
    p_y = alt.param(name="eje_y", value="pc2", bind=alt.binding_select(options=ejes, labels=[EJES[k] for k in ejes], name="Eje vertical: ", element=el))
    p_c = alt.param(name="colorear", value="estado", bind=alt.binding_select(options=list(COLOREAR), labels=list(COLOREAR.values()), name="Colorear por: ", element=el))
    p_gen = alt.param(name="genero_sel", value="Todos", bind=alt.binding_select(options=["Todos"] + sorted(ex.genero.unique()), name="Género real: ", element=el))
    p_fam = alt.param(name="familia_sel", value="Todos", bind=alt.binding_select(options=["Todos"] + ORDEN_FAM, name="Género agrupado real: ", element=el))
    p_res = alt.param(name="resultado_sel", value="Todos", bind=alt.binding_select(options=["Todos"] + ESTADOS, name="Resultado del modelo: ", element=el))
    p_val = alt.param(name="valencia_min", value=0, bind=alt.binding_range(min=0, max=1, step=0.05, name="Positividad mínima: ", element=el))
    filtro = (f"({p_gen.name} == 'Todos' || datum.genero == {p_gen.name}) && "
              f"({p_fam.name} == 'Todos' || datum.familia_real == {p_fam.name}) && "
              f"({p_res.name} == 'Todos' || datum.estado == {p_res.name}) && datum.valence >= {p_val.name}")
    etiquetas = json.dumps(EJES, ensure_ascii=False)
    escala_color = alt.Scale(domain=DOM_COLOR, range=RAN_COLOR)
    puntos = alt.Chart(ex).transform_calculate(
        x_val=f"datum[{p_x.name}]", y_val=f"datum[{p_y.name}]", c_val=f"datum[{p_c.name}]"
    ).transform_filter(filtro).mark_circle(size=28, opacity=0.5).encode(
        x=alt.X("x_val:Q", scale=alt.Scale(zero=False), axis=alt.Axis(title=None, labelOverlap=True)),
        y=alt.Y("y_val:Q", scale=alt.Scale(zero=False), axis=alt.Axis(title=None)),
        color=alt.Color("c_val:N", scale=escala_color, legend=None),
        tooltip=[alt.Tooltip("genero:N", title="Género real"), alt.Tooltip("familia_real:N", title="Género agrupado real"),
                 alt.Tooltip("pred1:N", title="Modelo dice (género)"), alt.Tooltip("p1:Q", title="Probabilidad del género", format=".0%"),
                 alt.Tooltip("pred2:N", title="2.º género"), alt.Tooltip("pred3:N", title="3.º género"),
                 alt.Tooltip("familia_pred:N", title="Modelo dice (género agrupado)"), alt.Tooltip("fam_p1:Q", title="Probabilidad del género agrupado", format=".0%"),
                 alt.Tooltip("estado:N", title="Resultado"), alt.Tooltip("particion:N", title="Partición"),
                 alt.Tooltip("x_val:Q", title="Eje horizontal", format=".2f"), alt.Tooltip("y_val:Q", title="Eje vertical", format=".2f")]
    ).properties(width=760, height=440)
    resumen = alt.Chart(ex).transform_filter(filtro).transform_joinaggregate(total="count()").transform_aggregate(
        n="count()", groupby=["estado", "total"]).transform_calculate(parte="datum.n / datum.total")
    rb = resumen.encode(y=alt.Y("estado:N", sort=ESTADOS, title=None, axis=alt.Axis(labelLimit=260)),
                        x=alt.X("parte:Q", title="Parte de las canciones que se ven", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1.1])))
    rbarras = rb.mark_bar(height=20, cornerRadiusEnd=4).encode(
        color=alt.Color("estado:N", scale=alt.Scale(domain=ESTADOS, range=list(COLOR_ESTADO.values())), legend=None),
        tooltip=[alt.Tooltip("estado:N", title="Resultado"), alt.Tooltip("n:Q", title="Canciones"), alt.Tooltip("total:Q", title="Canciones a la vista")])
    rtxt = rb.mark_text(align="left", dx=5, fontSize=14, fontWeight="bold").encode(text=alt.Text("parte:Q", format=".0%"), color=alt.value("#1a1a1a"))
    resumen_ch = alt.layer(rbarras, rtxt).properties(width=760, height=120, title=alt.TitleParams("Con el filtro actual: cuánto acierta el modelo, en género y en género agrupado"))
    # una línea que dice qué es cada eje (el título de un eje no puede depender de un control; el texto sí)
    ejes_txt = alt.Chart(pd.DataFrame({"a": [0]})).transform_calculate(
        t=f"'Horizontal: ' + ({etiquetas})[{p_x.name}] + '     ·     Vertical: ' + ({etiquetas})[{p_y.name}]"
    ).mark_text(align="left", baseline="middle", fontSize=14, fontWeight="bold", color="#1a1a1a").encode(text="t:N", x=alt.value(0), y=alt.value(10)).properties(width=760, height=20)
    return alt.vconcat(ejes_txt, puntos, resumen_ch).add_params(p_x, p_y, p_c, p_gen, p_fam, p_res, p_val).resolve_scale(color="independent"), etiquetas


_exp, ETIQUETAS_EJES = g_explora()
GRAFICOS = {"g-datos": g_datos(), "g-embudo": g_embudo(), "g-eta": g_eta(), "g-h4": g_h4(), "g-f1clase": g_f1clase(), "g-f1dist": g_f1dist(), "g-cargas": g_cargas(),
            "g-comp": g_comparacion(), "g-conf": g_confusiones(), "g-plano": g_plano(False), "g-plano-color": g_plano(True), "g-sil": g_silhouette(),
            "g-calor": g_calor(), "g-kacc": g_k_acc(), "g-res": g_resultado(), "g-topk": g_topk(), "g-conffam": g_conf_fam(),
            "g-explora": _exp}
SPECS = json.dumps({k: c.to_dict() for k, c in GRAFICOS.items()}, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")

# ---------------------------------------------------------------- textos y tablas de «Cómo lo sabemos»
oracion = (f"Con sólo su audio no se adivina el género exacto de una canción (se acierta {acc * 100:.0f} de cada 100, entre {N_GEN} géneros), "
           f"pero sí el género más amplio al que pertenece (se acierta {K10['accuracy'] * 100:.0f} de cada 100, entre {N_FAM} géneros agrupados), "
           f"y cuando el modelo se equivoca de género, en {p_vecino * 100:.0f} de cada 100 casos igual acierta el género agrupado.")
FILAS_SACADAS = BRONCE - len(df)

t_filtros = tabla(pd.DataFrame([
    ["Fuente original (bronce)", miles(BRONCE), f"Una fila por par canción–género. {miles(MULTIGENERO)} track_id aparecían con más de un género."],
    ["Plata (Entrega 1)", miles(len(df)), f"Una fila por track_id: de cada canción con varios géneros se conservó el primero (se sacaron {miles(FILAS_SACADAS)} filas). 15 columnas, sin nulos."],
    ["Entrenamiento (80 %)", miles(meta["n_train"]), "Todo lo que se elige —géneros agrupados, columnas, modelo— se elige acá, con validación cruzada."],
    ["Test (20 %)", miles(meta["n_test"]), "Se mira una vez. Las filas con descriptores idénticos quedan del mismo lado de la partición."],
    ["Audio repetido", f"{miles(AUDIO_REPETIDO)} filas", f"{miles(AUDIO_DISTINTO)} filas ({GRUPOS_REP} grupos) tienen el mismo audio con géneros distintos: ningún modelo de audio puede acertar a la vez las dos etiquetas."],
], columns=["Paso", "Canciones", "Qué se hizo"]))

t_comp = tabla(pd.DataFrame([[m, es(f_, 4) + " ± " + es(s_, 4), es(a_, 4)] for m, f_, s_, a_ in COMPARACION],
                            columns=["Modelo", "F1 macro CV (media ± desvío)", "Accuracy CV"]))
t_abl = tabla(pd.DataFrame([[n, c, es(f_, 4) + " ± " + es(s_, 4)] for n, c, f_, s_ in ABLACION], columns=["Columnas", "Cantidad", "F1 macro CV"]))
t_conf = tabla(confusiones.head(10).rename(columns={"real": "Género real", "predicho": "El modelo dijo", "errores": "Errores en el test"}))
rep = reporte.drop(index=[i for i in reporte.index if i not in set(df.track_genre)]).sort_values("f1-score", ascending=False)
t_gen = tabla(pd.DataFrame({"Mejores (F1)": [f"{g} ({es(v, 2)})" for g, v in rep["f1-score"].head(8).items()],
                            "Peores (F1)": [f"{g} ({es(v, 2)})" for g, v in rep["f1-score"].tail(8)[::-1].items()]}))
t_perm = tabla(pd.DataFrame([[c, es(v, 4)] for c, v in PERMUTACION], columns=["Columna", "Caída del F1 macro al mezclarla (test)"]))
imp = pd.Series(meta["importancia_impureza"]).sort_values(ascending=False).head(6)
t_imp = tabla(pd.DataFrame({"Columna (tras el preprocesamiento)": imp.index, "Importancia por impureza": [es(v, 3) for v in imp]}))


def _num(x):
    return "—" if pd.isna(x) else es(float(x), 3)


def _fila_cv(objetivo, modo, nombre):
    r = fam_cv[(fam_cv.Objetivo == objetivo) & fam_cv.Modo.str.startswith(modo)].iloc[0]
    return [nombre, int(r.Clases), _num(r["F1 macro"]), _num(r["F1 piso"]), _num(r.Accuracy), _num(r["Accuracy piso"]), _num(r.Kappa), _num(r["Top-2"]), _num(r["Top-3"])]


COLS_CV = ["Objetivo", "Clases", "F1 macro", "F1 del piso", "Accuracy", "Piso", "κ", "Top-2", "Top-3"]
t_fam_cv = tabla(pd.DataFrame([
    _fila_cv("Géneros (113)", "directo", "113 géneros (como los etiquetó la fuente)"), _fila_cv(MAPA_K2, "jer", "2 géneros agrupados (k = 2, el silhouette)"),
    _fila_cv(MAPA_K3, "jer", "3 géneros agrupados"), _fila_cv(MAPA_K10, "jer", "10 géneros agrupados (los de la página)"),
    _fila_cv("k-means k=20", "jer", "20 géneros agrupados"), _fila_cv("Manual 20", "jer", "20 agrupados a mano")], columns=COLS_CV))
t_fam_test = tabla(pd.DataFrame(
    [["113 géneros", 113, es(f1), es(piso_g["f1_macro"], 4), es(acc), es(piso_g["accuracy"]), es(top3)]] +
    [[f"{v['clases']} géneros agrupados", v["clases"], es(v["f1_macro"]), es(v["f1_piso"], 4), es(v["accuracy"]), es(v["accuracy_piso"]),
      es(v["top3"]) if "top3" in v else "—"] for v in meta["familias_test"].values()],
    columns=["Objetivo", "Clases", "F1 macro", "F1 del piso", "Accuracy", "Piso", "Top-3"]))

_por_fam = {}
for _g, _c in FAM.items():
    _por_fam.setdefault(_c, []).append(_g)
t_fam_lista = tabla(pd.DataFrame(
    [[etiqueta_familia(c), len(gs), rasgos(gs), ", ".join(sorted(gs))]
     for c, gs in sorted(_por_fam.items(), key=lambda kv: -len(kv[1]))], columns=["Género agrupado", "Géneros", "Rasgos que lo apartan del promedio", "Los géneros que quedaron juntos"]))
_k10 = fam_cv[fam_cv.Objetivo == MAPA_K10]
F_JER, F_DIR = _k10[_k10.Modo.str.startswith("jer")].iloc[0], _k10[_k10.Modo == "directo"].iloc[0]

# qué pares de géneros parecidos quedaron juntos y cuáles separados
_pares = [("latin", "latino"), ("heavy-metal", "black-metal"), ("kids", "children"), ("mandopop", "cantopop"), ("samba", "pagode"),
          ("techno", "detroit-techno"), ("ambient", "new-age"), ("dancehall", "j-dance"), ("jazz", "blues"), ("rock", "punk")]
_pares = [p for p in _pares if set(p) <= set(FAM)]
_juntos = [f"{a}–{b}" for a, b in _pares if FAM[a] == FAM[b]]
_separados = [f"{a}–{b}" for a, b in _pares if FAM[a] != FAM[b]]
p_conf_mismo = float((confusiones.real.map(FAM) == confusiones.predicho.map(FAM)).mean())
n_conf = len(confusiones)
mejores_f1 = rep["f1-score"].head(3)
peores_f1 = rep["f1-score"].tail(3)[::-1]
dist_med = f1_dist.groupby(pd.qcut(f1_dist.distancia, 3, labels=["cerca", "medio", "lejos"]), observed=True).f1.mean()
(S1, B1), (S2, B2) = polos("pc1"), polos("pc2")

COMO_DATOS = f"""
<h4>De dónde salen</h4>
<p>Del dataset <code>maharshipandya/spotify-tracks-dataset</code> de Hugging Face, un conjunto de canciones de Spotify con sus descriptores de audio y un género por fila,
armado por su autor. Lo baja el pipeline de la Entrega 1 (DAG de Airflow), deja una copia cruda (bronce), arma y valida la capa plata y publica
<code>{html.escape(CSV.name)}</code>. Fecha de los datos: <strong>{html.escape(FECHA_DATOS)}</strong>. La página se regenera con <code>build_app.py</code> a partir de ese archivo.</p>
<h4>Qué es una fila</h4>
<p>Una canción: <code>track_id</code> es único, así que no hay duplicados de la clave. Pero la misma grabación puede estar publicada en dos lanzamientos con otro
<code>track_id</code>; por eso la partición agrupa el audio idéntico.</p>
<h4>Qué se filtró y qué quedó</h4>{t_filtros}
<h4>Qué columnas no entran</h4>
<p><code>track_genre</code> es lo que se predice. <code>track_id</code> es un identificador. Las columnas derivadas del género que se
crearon en el análisis (como <code>is_electronic</code>) quedan afuera porque contienen la respuesta. <code>time_signature</code> sale
por una decisión de modelado, no por fuga: se mide en «Lo que encontramos» y en «El modelo: géneros».</p>
<h4>Cómo se construyeron los gráficos</h4>
<p>El primero cuenta canciones por género y se ordena de mayor a menor. El embudo no es una cadena de filtros sucesivos: las dos primeras barras son filas (de la fuente y de la plata) y las dos últimas
son subconjuntos de las {miles(len(df))} canciones de la plata (con audio idéntico a otra, y de esas, con géneros distintos). Los grupos de audio idéntico se detectan con una huella de las 13 columnas de entrada.</p>"""

COMO_HALLAZGOS = f"""
<h4>Qué se midió y con qué criterio</h4>
<p>η² es la suma de cuadrados entre géneros dividida por la suma de cuadrados total de cada columna: la parte de la variación que explica saber el género. Se interpreta con un semáforo fijado antes de medir:
rojo por debajo de 0,05, verde por encima de 0,25 y amarillo entre los dos. Para poder compararlas en un solo eje, <code>key</code>, <code>mode</code> y <code>time_signature</code> se tratan como números
sólo en esta medida (en el modelo son categóricas).</p>
<h4>Qué se sostuvo y qué no</h4>
<p><strong>Se sostuvo:</strong> <code>energy</code> y <code>loudness</code> se mueven juntas (Pearson {es(pearson)}, Spearman {es(spearman)}). Por separado explican el género con η² de {es(eta_en)} y {es(eta_lo)}; combinadas,
{es(ETA_COMBINADA)}: una mejora de {es(ETA_COMBINADA - eta_en)}, por debajo de la tolerancia de 0,02 fijada de antemano. En el modelo, sin embargo, sacar <code>loudness</code> bajó el F1 más que el desvío, así que se quedó.</p>
<p><strong>No se sostuvo:</strong> que el compás ayude a distinguir géneros. Partió en η² = 0,073 (amarillo); al separar poblaciones bajó a 0,054 (amarillo) con los 19 géneros que tienen al menos 20 % de canciones fuera de 4/4, y a 0,045 (rojo)
con los cinco de mayor proporción. Recalculado sobre las {miles(len(df))} canciones, da {es(eta_ts)} ({zona_eta2(eta_ts)}).</p>
<h4>Cómo se construyeron los gráficos</h4>
<p>En el de compases se muestran los 12 géneros con mayor parte de canciones fuera de 4/4, apilados al 100 %.</p>"""

COMO_MODELO = f"""
<h4>Métrica y piso</h4>
<p>F1 macro, declarada antes de experimentar: promedia el F1 de los {N_GEN} géneros por igual, así que no se puede esconder detrás de los
grandes. La accuracy y el top-k van de referencia. El piso es contestar siempre el género más frecuente: F1 macro {es(PISO_F1, 4)} y
accuracy {es(PISO_ACC)} en validación cruzada (acertar al azar es 1/{N_GEN} = {es(1 / N_GEN)}).</p>
<h4>Validación</h4>
<p>Se reserva un 20 % como test externo y el resto se valida con 5 pedazos (<code>StratifiedGroupKFold</code>, semilla {meta['semilla']}),
agrupando el audio idéntico para que ninguna copia caiga de los dos lados. El preprocesamiento (mediana, escala, one-hot,
<code>tempo</code> = 0 como faltante) se ajusta adentro de cada pedazo.</p>
<h4>La comparación completa</h4>{t_comp}
<h4>Qué columnas se usan</h4>
<p>Sacar <code>time_signature</code> cambia el F1 de 0,2200 a 0,2182, dentro del desvío, y deja una columna menos: se saca. Sacar
<code>loudness</code> sí baja más que el desvío: se queda. Las 21 restas entre descriptores empeoran el resultado y no se usan.</p>{t_abl}
<h4>El elegido</h4>
<p>Random Forest de 100 árboles; el ajuste fino no cambia la historia (el detalle está en la Parte 7 del notebook).</p>
<h4>El test, medido una vez</h4>
<p>F1 macro <strong>{es(f1)}</strong> (piso en el test: {es(piso_g['f1_macro'], 4)}), accuracy <strong>{es(acc)}</strong>, top-3 <strong>{es(top3)}</strong> y top-5
<strong>{es(meta['top5_test'])}</strong>, sobre {miles(meta['n_test'])} canciones. En validación cruzada dio {es(meta['f1_macro_cv'], 4)}
± {es(meta['f1_cv_desvio'], 4)}: la búsqueda fue honesta. El modelo memoriza el entrenamiento (F1 de entrenamiento ≈ 0,99), y aun así
generaliza mejor que los otros cinco tipos de modelos.</p>
<h4>F1 por género y distancia al más parecido</h4>
<p>El F1 de cada género sale del reporte de clasificación del test. La distancia al género más parecido es la distancia euclídea entre los perfiles de audio estandarizados de dos géneros
(el promedio de sus canciones de entrenamiento en las 10 columnas numéricas); para cada género se toma la del vecino más cercano. La correlación de Spearman entre las dos es {es(rho_vecino, 2)}.
Dividiendo los géneros en tres tercios por esa distancia, el F1 promedio es {es(dist_med['cerca'], 2)} (más cerca), {es(dist_med['medio'], 2)} y {es(dist_med['lejos'], 2)} (más lejos).</p>
<h4>Dónde se equivoca</h4>
<p>Los errores más grandes son entre géneros que suenan igual o que son el mismo con otro nombre.</p>{t_conf}{t_gen}
<h4>Las canciones para escuchar</h4>
<p>De cada par de géneros, se toma la canción del test en la que el modelo estuvo más seguro del otro género. Los reproductores son los de Spotify y necesitan conexión.</p>
<h4>En qué se apoya</h4>
<p>Mezclando una columna a la vez en el test, la que más hace caer el F1 es <code>instrumentalness</code>. Las columnas que parecen
redundantes (energía, volumen) se reparten el aporte: una importancia baja no prueba que la columna no sirva.</p>{t_perm}{t_imp}"""

COMO_CAMBIO = f"""
<h4>Qué se agrupa y por qué géneros y no canciones</h4>
<p>Se agrupan <strong>géneros</strong>: cada uno se representa con su perfil medio en las 10 columnas numéricas (calculado sólo con el entrenamiento, <code>tempo</code> = 0 como faltante) y k-means agrupa los {N_GEN} perfiles,
previamente estandarizados (semilla {SEMILLA}). Es una agrupación sin usar las etiquetas de género de las canciones (aprendizaje no supervisado). Agrupar canciones daría un objetivo
que es una función de las mismas columnas: cualquier clasificador lo aprende casi perfecto sin decir nada sobre géneros (en el notebook, un árbol predice el grupo de una canción con F1 cercano a 1 y su género con 0,1).</p>
<h4>Los géneros que quedaron juntos en cada género agrupado</h4>{t_fam_lista}
<h4>El PCA es sólo para dibujar</h4>
<p>El PCA proyecta los {N_GEN} perfiles de 10 números a 2 ejes que conservan la mayor parte de la variación ({pc(var_gen[0])} el primero y {pc(var_gen[1])} el segundo, {pc(var_gen[0] + var_gen[1])} entre los dos).
El signo de un eje es arbitrario; se fijó para que energía (eje 1) y positividad (eje 2) crezcan. k-means agrupa con las 10 columnas, no con los 2 ejes.</p>
<h4>Cómo se eligió k</h4>
<p>El silhouette elige k = 2 ({es(SILHOUETTE[2], 2)}) y queda entre {es(min(v for k, v in SILHOUETTE.items() if k > 2), 2)} y
{es(max(v for k, v in SILHOUETTE.items() if k > 2), 2)} de k = 3 en adelante, y la inercia no muestra un codo: es un degradé y no hay grupos naturales.
Con k = 2 el modelo casi no aporta (el piso ya acierta {pc(_objetivos_cv().piso[1])}). Se usa k = {N_FAM} porque es donde el F1 macro más gana sobre su piso y porque todavía es una granularidad útil para leer.
No es la elección del silhouette, y por eso se muestran las dos.</p>
<h4>Género y género agrupado, medidos en paralelo</h4>
<p>No hay un segundo modelo: la probabilidad de un género agrupado es la suma de las probabilidades de sus géneros. En validación cruzada, entrenar directo con el género agrupado
como objetivo da prácticamente lo mismo (accuracy {es(F_DIR.Accuracy)} contra {es(F_JER.Accuracy)}), así que no hace falta un modelo nuevo.</p>
<p><strong>Validación cruzada</strong> (5 pedazos, mismos folds que los géneros):</p>{t_fam_cv}
<p><strong>Test</strong> (una sola vez, con el modelo final; el piso es contestar siempre el género agrupado más grande del entrenamiento):</p>{t_fam_test}
<p>DBSCAN (<code>min_samples</code> = 4, <code>eps</code> = percentil 90 de la distancia de cada género a su cuarto vecino) se usó para ver qué géneros no se parecen
a ninguno; en k-means eso se nota en que <code>comedy</code> termina solo.</p>
<h4>Cómo se construyó cada gráfico</h4>
<p>Las cargas son los pesos de cada columna en cada eje del PCA. El mapa de calor cuenta géneros, no canciones. La matriz de confusión usa las {miles(len(test))} canciones del test y normaliza por fila.</p>
<h4>Por qué «Probá el modelo» corre en Streamlit</h4>
<p>Un bosque de 100 árboles sin límite de profundidad y con {N_GEN} clases no se puede escribir como una fórmula dentro de una página.
La alternativa que sí entra en el navegador es la regresión logística (F1 macro 0,1458 ± 0,0031), que queda lejos del
mejor: no está a menos de un desvío. Se elige Streamlit y se conserva el mejor modelo. Para que quepa en GitHub, el bosque
se guarda en un formato compacto (28 MB en vez de ~330 MB) que da las mismas probabilidades que scikit-learn.</p>"""

chips = "".join(f'<span class="chip" style="background:{COLOR_FAMILIA.get(f_, GRIS)}">{html.escape(f_)} · {n_}</span>' for f_, n_ in _n_gen_fam.items())
top_conf = confusiones[confusiones.real.map(FAM) == confusiones.predicho.map(FAM)].head(3)
ejemplos_conf = ", ".join(f"{r.real} y {r.predicho}" for r in top_conf.itertuples())
_p_mismas = float((confusiones.head(12).real.map(FAM) == confusiones.head(12).predicho.map(FAM)).mean())
n_piso_f = K10["accuracy_piso"]


def _lista_f1(serie, por_vecino=False):
    if por_vecino:
        return ", ".join(f"<strong>{g}</strong> (F1 {es(v, 2)}; el más parecido es {vecino.parecido[g]}, a una distancia de {es(vecino.distancia[g], 2)})" for g, v in serie.items())
    return ", ".join(f"<strong>{g}</strong> (F1 {es(v, 2)}; {rasgos_genero(g)})" for g, v in serie.items())


def audios_html():
    """Dos pares de géneros que el modelo confunde, con el reproductor de Spotify de cada canción."""
    bloques = []
    for par in EJEMPLOS:
        tarjetas = ""
        for e in par:
            if not e:
                continue
            tarjetas += (f'<div class="audio"><p><b>{html.escape(e["real"])}</b> · el modelo dijo <b>{html.escape(e["dijo"])}</b> ({pc(e["p"])})</p>'
                         f'<iframe src="https://open.spotify.com/embed/track/{e["id"]}" height="152" loading="lazy" allow="encrypted-media; clipboard-write" title="{html.escape(e["real"])}"></iframe>'
                         f'<a href="https://open.spotify.com/track/{e["id"]}" target="_blank" rel="noopener">Abrir en Spotify</a></div>')
        bloques.append(f'<div class="audios">{tarjetas}</div>')
    return "".join(bloques)


_orden_dots = sorted(FAM, key=lambda g_: (ORDEN_FAM.index(FAM_ETIQ[g_]), g_))
_gen_conf = sorted(set(confusiones.head(12).real) | set(confusiones.head(12).predicho))
_pref = [("latin", "latino"), ("kids", "children"), ("mandopop", "cantopop"), ("heavy-metal", "black-metal"), ("samba", "pagode"), ("detroit-techno", "chicago-house")]
_en_conf = {frozenset((r.real, r.predicho)) for r in confusiones.itertuples()}
_ej = [p for p in _pref if frozenset(p) in _en_conf][:3] or [(r.real, r.predicho) for r in top_conf.itertuples()]
pares_html = "".join(f"<span>{html.escape(a_)} ≈ {html.escape(b_)}</span>" for a_, b_ in _ej)


def puntos_html(modo):
    """113 puntos, uno por género, en el mismo orden en los tres paneles: gris, naranja si se confunde mucho, o del color de su género agrupado."""
    out = []
    for g_ in _orden_dots:
        c = "#b9c0c8" if modo == 1 else (NARANJA if modo == 2 and g_ in _gen_conf else "#d6d9dd") if modo == 2 else COLOR_FAMILIA.get(FAM_ETIQ[g_], GRIS)
        out.append(f'<i style="background:{c}" title="{html.escape(g_)}"></i>')
    return "".join(out)


# ---------------------------------------------------------------- el cuerpo de la página
CUERPO = f"""
<section id="portada"><p class="etapa tallo">El proyecto</p>
<h1>¿Se puede predecir el género de una canción por su audio?</h1>
<p class="lead">Con {N_GEN} géneros, el audio no alcanza para adivinar el género exacto. Si agrupamos los géneros que suenan parecido en {N_FAM} géneros más amplios, el mismo modelo acierta mucho más.
Esta página cuenta ese camino, desde de dónde salieron los datos, y te deja probarlo.</p>
<p class="oracion">{oracion}</p>
{numeros([(es(f1, 2), f"F1 macro con <strong>{N_GEN} géneros</strong> en el test. El piso, que contesta siempre el género más frecuente, saca {es(piso_g['f1_macro'], 4)}"),
          (es(K10['f1_macro'], 2), f"F1 macro con <strong>{N_FAM} géneros agrupados</strong> en el test. El piso saca {es(K10['f1_piso'], 3)}"),
          (pc(p_vecino), "de las veces que el modelo se equivoca de género, el género agrupado que responde es el correcto")])}
<p class="nota">Medido sobre {miles(meta['n_test'])} canciones de test ({miles(len(df))} en total, {N_GEN} géneros). Accuracy: {pc(acc)} con géneros (el piso: {pc(piso_g['accuracy'], 1)}) y
{pc(K10['accuracy'])} con géneros agrupados (el piso: {pc(n_piso_f)}).</p></section>

<section id="datos"><p class="etapa tallo">Los datos</p>
<h2>Nos dieron el género ya puesto: {N_GEN} géneros en {miles(len(df))} canciones, y a casi 1 de cada 5 la fuente le daba más de uno</h2>
{numeros([(miles(BRONCE), "filas en la fuente original, una por par canción–género"), (str(N_GEN), f"géneros, con {miles(conteo.median())} canciones en la mediana: casi no hay desbalance"),
          (pc(MULTIGENERO / len(df)), "de las canciones aparecían con más de un género en la fuente")])}
<p>Partimos de una pregunta: <em>¿es posible predecir el género musical de una canción usando únicamente sus características de audio?</em> Para contestarla hacía falta un conjunto de canciones con su audio medido y su género conocido.</p>
<h3 class="sub">De dónde salieron los datos</h3>
<div class="historia">
<div class="hito"><span class="n">1</span><div class="ic">🎧</div><b>Primer intento: Spotify</b><p>Queríamos bajar las canciones, su audio y su género directo de la API de Spotify.</p></div>
<div class="flecha-h">→</div>
<div class="hito mal"><span class="n">2</span><div class="ic">🔒</div><b>Spotify cerró su API abierta</b><p>La restringió casi por completo, para que terceros no usen sus datos para entrenar modelos de inteligencia artificial y para monopolizar sus propias métricas comerciales.</p></div>
<div class="flecha-h">→</div>
<div class="hito bien"><span class="n">3</span><div class="ic">📦</div><b>Plan B: un dataset ya armado</b><p>Cargamos uno descargado de Hugging Face: <code>maharshipandya/spotify-tracks-dataset</code>, con {miles(BRONCE)} filas.</p></div>
<div class="flecha-h">→</div>
<div class="hito"><span class="n">4</span><div class="ic">🏷️</div><b>Un límite: los géneros no los elegimos</b><p>No pudimos armar nosotros la lista: ya vienen definidos por el autor. Algunos nombres casi nadie los conoce:</p><div class="mini-chips"><span>j-idol</span><span>grindcore</span><span>sertanejo</span><span>idm</span></div></div>
</div>
<div class="col-chips"><b>Lo que traía cada canción:</b> <span>duración</span><span>bailabilidad</span><span>energía</span><span>tono</span><span>volumen</span><span>modo</span><span>habla</span><span>acústica</span><span>instrumental</span><span>en vivo</span><span>positividad</span><span>tempo</span><span>compás</span><span>+ el género</span></div>
<h3 class="sub">«Un género» es algo amplio y subjetivo</h3>
<p>Para cada persona un género es un término distinto: lo que uno llama <em>rock</em>, otro lo separa en <code>rock</code>, <code>alt-rock</code>, <code>hard-rock</code>, <code>punk-rock</code> y <code>grunge</code>.
En este dataset conviven <code>latin</code> y <code>latino</code>, <code>kids</code> y <code>children</code>, <code>mandopop</code> y <code>cantopop</code>. Cada barra del gráfico es uno de los {N_GEN} géneros.
Recorrelo hacia el costado, o elegí uno para resaltarlo.</p>
<div class="controles" id="c-datos"></div><div class="grafico" id="g-datos"></div>
<h3 class="sub">Cuánta de esa etiqueta es ambigua</h3>
<p>De arriba hacia abajo, en gris lo que quedó y en naranja claro lo que sacamos. Las dos barras de abajo no se sacan: son las canciones con una etiqueta que el audio no puede resolver.</p>
<div class="grafico" id="g-embudo"></div>
<p class="nota">Esas {miles(AUDIO_DISTINTO)} filas son un techo: un modelo que sólo mira el audio no puede acertar a la vez dos etiquetas para la misma grabación.</p>
<details><summary>Cómo lo sabemos</summary>{COMO_DATOS}</details></section>

<section id="hallazgos"><p class="etapa tallo">Lo que encontramos</p>
<h2>Los géneros se distinguen sobre todo por {lista(mejores)}; el compás casi no los separa</h2>
{numeros([(es(float(eta_orden.eta2.iloc[0]), 2), f"η² de {CORTO[eta_orden.columna.iloc[0]]}, la columna que más separa géneros"),
          (pc(share_44), "de las canciones están en compás 4/4"),
          (es(eta_ts, 2), "η² del compás: lo que explica saber el género")])}
<p>Para cada columna de audio medimos cuánto de su variación se explica sabiendo el género (η²): cuanto más alto, más separa a los géneros. Ninguna llega a 0,6, y la mayoría queda en la zona intermedia:
el audio dice algo del género, pero lejos de decirlo todo.</p>
<div class="grafico" id="g-eta"></div>
<p>Encontramos que <strong>el compás casi no sirve para distinguir géneros</strong>. El 4/4 domina en casi todos (izquierda), incluso en los que más se apartan de él. Y cuanto más nos acercamos a los géneros donde el compás
debería importar, menos importa: el η² baja de {es(H4_PASOS[0][1])} a {es(H4_PASOS[1][1])} y a {es(H4_PASOS[2][1])} (derecha). Por eso <code>time_signature</code> queda afuera del modelo.</p>
<div class="grafico" id="g-h4"></div>
<p class="nota">Lo que se ve en el análisis es que ninguna columna separa los géneros por sí sola. Lo que sigue es ver qué logra un modelo que las usa todas juntas.</p>
<details><summary>Cómo lo sabemos</summary>{COMO_HALLAZGOS}</details></section>

<section id="modelo"><p class="etapa tallo">El modelo: géneros</p>
<h2>Con {N_GEN} géneros el modelo llega a un F1 macro de {es(f1, 2)}: le gana al piso por mucho, pero hay géneros que casi no reconoce</h2>
{numeros([(es(f1, 2), f"F1 macro en el test (el piso: {es(piso_g['f1_macro'], 4)})"), (pc(acc), f"accuracy en el test: acierta el género exacto de {acc * 100:.0f} de cada 100"),
          (pc(top3), "de las veces el género correcto está entre las tres primeras respuestas")])}
<p>La métrica es el F1 macro, que pesa igual a los {N_GEN} géneros. Entre seis tipos de modelos, el Random Forest gana por más que el desvío (abajo); el resultado en el test, medido una sola vez, es el de los números grandes.</p>
<div class="grafico" id="g-comp"></div>
<h3 class="sub">Qué géneros reconoce y cuáles no</h3>
<p>El F1 macro es un promedio, y esconde que unos géneros se reconocen muy bien y otros casi nunca. Cada barra es el F1 de un género en el test, de mayor a menor.</p>
<div class="grafico" id="g-f1clase"></div>
<p>Los que mejor salen son géneros con un perfil de audio extremo, que no se parece a ningún otro: {_lista_f1(mejores_f1)}.
Los que peor salen son géneros con otros casi iguales al lado: {_lista_f1(peores_f1, True)}.</p>
<h3 class="sub">Por qué: los parecidos se pisan</h3>
<div class="leer"><b class="t">Cómo leer este gráfico</b><ul>
<li><b>Cada punto</b> es un género (pasá el mouse para ver cuál es y cuál es su vecino más parecido).</li>
<li><b>Eje horizontal:</b> qué tan lejos queda el género más parecido. Cada género tiene un perfil de audio (el promedio de sus canciones en cada columna); acá se mide la distancia entre ese perfil y el del género que más se le parece. Más a la izquierda, más parecido (casi idénticos); más a la derecha, más único. Está en escala logarítmica para que los valores chicos, donde se amontona la mayoría, no queden pegados.</li>
<li><b>Eje vertical:</b> el F1 del género en el test: 0 es que no acierta nunca y 1 es que acierta siempre.</li>
<li><b>La línea punteada</b> es la tendencia: sube de izquierda a derecha.</li></ul></div>
<p>Cuanto más cerca está el género más parecido, peor sale: el F1 promedio es {es(dist_med['cerca'], 2)} para el tercio con vecino más cercano y {es(dist_med['lejos'], 2)} para el tercio con vecino más lejano.</p>
<div class="grafico" id="g-f1dist"></div>
<h3 class="sub">Dónde se confunde</h3>
<p>Estas son las confusiones más grandes del test. En azul, los dos géneros quedan en el mismo género agrupado (que vemos en la sección siguiente); en naranja, no.</p>
<div class="grafico" id="g-conf"></div>
<p>Escuchá dos de esos pares. Para cada uno, una canción de cada género, justo de las que el modelo confundió. Suenan casi igual: la fuente les puso dos nombres distintos, pero musicalmente son lo mismo.</p>
{audios_html()}
<p class="destacado"><strong>No es un modelo mal ajustado:</strong> le estamos pidiendo al audio que distinga lo que el audio no distingue. Si <code>latin</code> y <code>latino</code> son lo mismo para el oído, tiene poco sentido exigir que el modelo los separe.
<span class="sal">La salida es dejar de exigirlo: agrupar los géneros que suenan igual.</span></p>
<details><summary>Cómo lo sabemos</summary>{COMO_MODELO}</details></section>

<section id="familias"><p class="etapa tallo">El cambio: géneros agrupados</p>
<h2>Agrupando los {N_GEN} géneros en {N_FAM} géneros más amplios, el mismo modelo sube de F1 macro {es(f1, 2)} a {es(K10['f1_macro'], 2)}</h2>
{numeros([(es(K10['f1_macro'], 2), f"F1 macro con {N_FAM} géneros agrupados en el test, contra {es(f1, 2)} con {N_GEN} géneros"),
          (pc(K10["accuracy"]), f"accuracy con géneros agrupados, contra {pc(K10['accuracy_piso'])} del piso"),
          (pc(K10["top3"]), "de las veces el género agrupado correcto está entre las tres primeras respuestas")])}
<h3 class="sub">El problema con los géneros, y cómo lo resolvemos</h3>
<div class="trio">
<div class="panel p1"><span class="k">1 · El problema</span><div class="g">{N_GEN} <small>géneros</small></div>
<div class="puntos">{puntos_html(1)}</div><p>Acertar uno al azar es {pc(1 / N_GEN, 1)}: cada canción tiene otros {N_GEN - 1} géneros para confundirse.</p></div>
<div class="flecha-h">→</div>
<div class="panel p2"><span class="k">2 · La causa</span><div class="g">{len(_gen_conf)} <small>géneros en los errores más grandes</small></div>
<div class="puntos">{puntos_html(2)}</div><div class="pares">{pares_html}</div><p>En naranja, los géneros que más se confunden entre sí: suenan casi igual.</p></div>
<div class="flecha-h">→</div>
<div class="panel p3"><span class="k">3 · La salida</span><div class="g">{N_FAM} <small>géneros agrupados</small></div>
<div class="puntos">{puntos_html(3)}</div><p>Agrupamos los géneros que suenan parecido y medimos las dos cosas en paralelo: el género y el género agrupado.</p></div>
</div>
<div class="cambio">
<div class="card vieja"><span class="rot">Género fino</span><h4>{N_GEN} géneros, como los etiquetó la fuente</h4>
<p>F1 macro {es(f1, 2)}; acierta {acc * 100:.0f} de cada 100.</p></div>
<div class="flecha">→</div>
<div class="card nueva"><span class="rot">Género amplio</span><h4>{N_FAM} géneros agrupados por cómo suenan</h4>
<p>F1 macro {es(K10['f1_macro'], 2)}; acierta {K10['accuracy'] * 100:.0f} de cada 100.</p></div>
</div>
<p>Seguimos prediciendo el género de la canción; lo que cambia es qué tan fino es el género. Nos dimos cuenta al analizar por qué el modelo daba tan mal: los mayores errores eran entre géneros similares, y {_p_mismas * 100:.0f} % de
las 12 confusiones más grandes caen dentro del mismo grupo.</p>
<h3 class="sub">Por qué {N_GEN} géneros es demasiado fino para el audio</h3>
<div class="razones3">
<div class="razon"><div class="ic">🏷️</div><h4>La etiqueta no es del sonido</h4><div class="big">{pc(MULTIGENERO / len(df))}</div>
<p>de las canciones figuraban con más de un género en la fuente.</p>
<div class="fila-b"><span class="l">Más de un género</span><div class="mb"><i style="width:{MULTIGENERO / len(df) * 100:.1f}%;background:var(--naranja)"></i></div><span class="v">{pc(MULTIGENERO / len(df))}</span></div>
<p>Y {miles(AUDIO_DISTINTO)} filas tienen el mismo audio con géneros distintos.</p></div>
<div class="razon"><div class="ic">👯</div><h4>Los parecidos se pisan</h4><div class="big">{es(rho_vecino, 2)}</div>
<p>correlación entre qué tan lejos está el género más parecido y su F1.</p>
<div class="fila-b"><span class="l">Vecino cercano</span><div class="mb"><i style="width:{dist_med['cerca'] * 100:.0f}%;background:var(--naranja)"></i></div><span class="v">{es(dist_med['cerca'], 2)}</span></div>
<div class="fila-b"><span class="l">Vecino lejano</span><div class="mb"><i style="width:{dist_med['lejos'] * 100:.0f}%;background:#1d4e89"></i></div><span class="v">{es(dist_med['lejos'], 2)}</span></div>
<p>F1 promedio de cada tercio de géneros.</p></div>
<div class="razon"><div class="ic">🎯</div><h4>El exacto, entre 113, deja poco margen</h4><div class="big">{pc(top3)} → {pc(K10["top3"])}</div>
<p>de las veces el correcto está entre las tres primeras respuestas.</p>
<div class="fila-b"><span class="l">{N_GEN} géneros</span><div class="mb"><i style="width:{top3 * 100:.0f}%;background:#1d4e89"></i></div><span class="v">{pc(top3)}</span></div>
<div class="fila-b"><span class="l">{N_FAM} agrupados</span><div class="mb"><i style="width:{K10["top3"] * 100:.0f}%;background:var(--azul)"></i></div><span class="v">{pc(K10["top3"])}</span></div></div>
</div>
<h3 class="sub">1 · Dónde vive cada género: el plano del audio</h3>
<p>Cada canción tiene 10 números de audio (duración, bailabilidad, energía, volumen…). Para cada género promediamos esos 10 números sobre sus canciones: así cada género queda representado por un <strong>perfil de 10 números</strong>.
Un perfil de 10 números no se puede dibujar. El <strong>PCA</strong> resuelve eso: busca los dos ejes a lo largo de los cuales los {N_GEN} perfiles más se diferencian, y deja cada género como un punto en ese plano.
Qué significa cada eje lo dicen los pesos de las columnas: barras a la derecha son columnas que suben a medida que avanzás por el eje, y a la izquierda, columnas que bajan.</p>
<div class="grafico" id="g-cargas"></div>
<p>El <strong>eje 1</strong> ({pc(var_gen[0])} de la variación) sube con {lista(S1)} y baja con {lista(B1)}: de izquierda a derecha, de lo suave y acústico a lo fuerte y enérgico.
El <strong>eje 2</strong> ({pc(var_gen[1])}) sube con {lista(S2)} y baja con {lista(B2)}.</p>
<div class="grafico" id="g-plano"></div>
<p>Así, sin ningún color, se ve que los géneros forman <strong>una sola nube continua</strong>: no hay islas separadas. Los géneros parecidos quedan casi en el mismo punto, y eso es lo que el modelo no logra distinguir.</p>
<h3 class="sub">2 · Armar los grupos: clusterización</h3>
<p>Para cortar la nube en grupos hicimos una clusterización con <strong>k-means</strong>: agrupa los géneros cuyos perfiles de audio están cerca, sin mirar ninguna etiqueta. Hay que elegir cuántos grupos (k).
El silhouette, que mide qué tan nítidos son los grupos, elige k = 2. Pero que lo elija no quiere decir que haya dos grupos: de k = 3 en adelante queda plano, es decir, no hay una cantidad natural.</p>
<div class="grafico" id="g-sil"></div>
<h3 class="sub">¿Por qué {N_FAM} y no 2?</h3>
<p>Con k = 2 se parte el degradé en dos mitades. En el mapa de calor, cada fila es uno de los {N_FAM} grupos y cada columna una mitad de k = 2; el número es la cantidad de géneros. Varios de los {N_FAM} grupos cruzan esa frontera.</p>
<div class="grafico" id="g-calor"></div>
<p>Y la razón de fondo: con 2 grupos, contestar siempre el más grande ya acierta {pc(_objetivos_cv().piso[1])}, así que el modelo casi no aporta. Con {N_FAM} géneros agrupados es donde más gana sobre su piso.
A la izquierda, el punto naranja es el piso y el azul es el modelo; el número es la diferencia. A la derecha, lo mismo en F1 macro.</p>
<div class="grafico" id="g-kacc"></div>
<h3 class="sub">3 · Ponerle nombre a cada grupo</h3>
<p>Con k = {N_FAM} cortamos la misma nube en {N_FAM} zonas. Después, nosotros le dimos un nombre a cada una analizando qué géneros quedaron juntos y cuáles separados. Pasá el mouse por un punto para ver el género.</p>
<div class="grafico" id="g-plano-color"></div>
<p><strong>Qué quedó junto:</strong> {lista(_juntos) if _juntos else "—"}, varios de los pares que el modelo confundía. <strong>Qué quedó separado:</strong> {lista(_separados) if _separados else "ninguno de los pares que miramos"}.
De las {n_conf} confusiones más grandes, {p_conf_mismo * 100:.0f} % son entre géneros que quedaron en el mismo grupo: por eso, al agrupar, buena parte de esos errores pasa a ser un acierto.</p>
<h3 class="sub">4 · El resultado, géneros y géneros agrupados lado a lado</h3>
<p>Medidos con el mismo modelo, en el test y una sola vez. El F1 macro es la métrica principal; la accuracy va de referencia.</p>
<div class="grafico" id="g-res"></div>
<p>Dar más de un intento ayuda a las dos preguntas, pero a la de géneros agrupados le alcanza con menos. Las líneas naranjas son el azar.</p>
<div class="grafico" id="g-topk"></div>
<p>¿Qué géneros agrupados se reconocen mejor? Cada fila es un género agrupado real y muestra a dónde fueron sus canciones; la diagonal es el acierto.</p>
<div class="grafico" id="g-conffam"></div>
<details><summary>Cómo lo sabemos</summary>{COMO_CAMBIO}</details></section>

<section id="explora"><p class="etapa copa">Tu turno · Explorá</p>
<h2>{miles(N_PUNTOS)} canciones, con lo que dijo el modelo sobre cada una, para recorrer a tu manera</h2>
<p>Empezá por el panorama: cada punto es una canción ubicada según las dos componentes principales de su audio, y el color dice si el modelo acertó el género (azul oscuro), sólo el género agrupado (azul) o ninguno (naranja).
Después elegí otros ejes, otro color, filtrá por género, género agrupado o resultado, y pasá el mouse por un punto para ver géneros y géneros agrupados, reales y predichos. La barra de abajo resume lo que queda a la vista.
Para las canciones de entrenamiento la respuesta sale de la validación cruzada: la dio un modelo que no la había visto.</p>
<div class="controles" id="c-explora"></div><div class="leyenda" id="leyenda-explora"></div><div class="grafico" id="g-explora"></div>
<p class="nota">Se dibuja un sorteo de {miles(N_PUNTOS)} de las {miles(len(df))} canciones (semilla {SEMILLA}). Los ejes recortan el 0,5 % más extremo de cada lado. Las componentes principales se calculan con las
10 columnas numéricas, sin usar el género.</p></section>

<section id="proba"><p class="etapa copa">Tu turno · Probá el modelo</p>
<h2>Armá una canción y mirá qué género agrupado y qué género le daría el modelo</h2>
<p>Cada deslizador va del mínimo al máximo que vio el entrenamiento, así que no se puede cargar un valor desconocido. El modelo corre
en Streamlit y devuelve el género agrupado más probable y, al lado, los cinco géneros más probables.
<a href="$url" target="_blank" rel="noopener">Abrir en otra pestaña</a>.</p>
<iframe src="$url/?embed=true" title="Probá el modelo" loading="lazy"></iframe></section>
"""


# ---------------------------------------------------------------- la página
_mayor = int(alt.SCHEMA_VERSION.lstrip("v").split(".")[0])          # la página carga la misma versión mayor de Vega-Lite que usó Altair
CDN = {5: ("5", "5", "6"), 6: ("6", "6", "7")}.get(_mayor, ("6", "6", "7"))

LOGO_SVG = (
    '<svg viewBox="0 0 64 64" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Robot con auriculares y una nota musical">'
    '<rect x="6" y="34" width="7" height="14" rx="3" fill="#d95926"/><rect x="51" y="34" width="7" height="14" rx="3" fill="#d95926"/>'
    '<rect x="12" y="26" width="40" height="28" rx="8" fill="#2a78d6"/>'
    '<circle cx="26" cy="38" r="4.2" fill="#fff"/><circle cx="38" cy="38" r="4.2" fill="#fff"/>'
    '<circle cx="27" cy="38" r="1.8" fill="#1a1a1a"/><circle cx="39" cy="38" r="1.8" fill="#1a1a1a"/>'
    '<rect x="22" y="46.5" width="3" height="4" rx="1.5" fill="#fff"/><rect x="27" y="44.5" width="3" height="8" rx="1.5" fill="#fff"/>'
    '<rect x="32" y="46" width="3" height="5" rx="1.5" fill="#fff"/><rect x="37" y="44.5" width="3" height="8" rx="1.5" fill="#fff"/>'
    '<rect x="42" y="46.5" width="3" height="4" rx="1.5" fill="#fff"/>'
    '<ellipse cx="28" cy="21" rx="6" ry="4.2" transform="rotate(-20 28 21)" fill="#1a1a1a"/>'
    '<line x1="33.2" y1="20" x2="33.2" y2="4" stroke="#1a1a1a" stroke-width="2.6" stroke-linecap="round"/>'
    '<path d="M33.2 4 C41 6 43 11 41 17" fill="none" stroke="#1a1a1a" stroke-width="2.6" stroke-linecap="round"/></svg>')
from urllib.parse import quote   # el ícono de la pestaña lleva el mismo dibujo sobre un fondo blanco, para que se vea en modo oscuro
FAVICON = "data:image/svg+xml," + quote(LOGO_SVG.replace(">", '><rect width="64" height="64" rx="14" fill="#fff"/>', 1))

PAGINA = Template("""<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>De predecir géneros a predecir familias · GenreML</title>
<link rel="icon" href="$favicon">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600&family=Source+Sans+3:wght@400;600;700&display=swap" rel="stylesheet">
<style>
:root{--tinta:#1a1a1a;--gris:#555;--suave:#f5f4f1;--linea:#dedbd4;--tallo:#1d4e89;--copa:#b5541c;--fondo:#fff;--azul:#2a78d6;--naranja:#d95926}
*{box-sizing:border-box} html{scroll-behavior:smooth}
body{margin:0;color:var(--tinta);background:var(--fondo);font:18px/1.55 "Source Sans 3","Segoe UI",Helvetica,Arial,sans-serif}
h1,h2{font-family:Fraunces,Georgia,serif;font-weight:600}
nav{position:fixed;inset:0 auto 0 0;width:230px;padding:28px 18px;border-right:1px solid var(--linea);background:#faf9f7;overflow-y:auto}
nav .marca{display:flex;flex-direction:column;align-items:center;text-align:center;gap:6px;margin:0 0 22px}nav .marca svg{width:56px;height:56px;flex:none}nav .marca p{margin:0;font-size:12.5px;font-weight:600;letter-spacing:.03em;color:var(--tinta)}
nav h3{font-size:12px;letter-spacing:.08em;text-transform:uppercase;margin:22px 0 6px;padding-left:12px}
nav .tallo h3{color:var(--tallo)} nav .copa h3{color:var(--copa)}
nav ol{list-style:none;margin:0;padding:0 0 0 12px} nav .tallo ol{border-left:3px solid var(--tallo)} nav .copa ol{border-left:3px solid var(--copa)}
nav li a{display:block;padding:5px 0 5px 12px;color:var(--tinta);text-decoration:none;font-size:15px;line-height:1.3}
nav .tallo li a:hover,nav .tallo li a.activo{color:var(--tallo);font-weight:600} nav .copa li a:hover,nav .copa li a.activo{color:var(--copa);font-weight:600}
nav .copa-nota{font-size:12.5px;color:var(--gris);padding-left:12px;margin:8px 0 0;line-height:1.4}
main{margin-left:230px;padding:0 40px 80px;display:flex;flex-direction:column;align-items:center}
section{width:100%;max-width:1040px;margin:0 auto;padding:56px 0 24px;border-bottom:1px solid var(--linea)} section:last-of-type{border-bottom:none}
.etapa{font-size:13px;letter-spacing:.08em;text-transform:uppercase;font-weight:700;margin:0 0 6px}
.etapa.tallo{color:var(--tallo)} .etapa.copa{color:var(--copa)}
h1{font-size:42px;line-height:1.15;margin:0 0 18px;max-width:24ch} h2{font-size:29px;line-height:1.25;margin:0 0 14px;max-width:34ch}
h3.sub{font-size:21px;margin:34px 0 8px;color:var(--tallo)}
p,li{max-width:78ch} .lead{font-size:21px;color:var(--gris);max-width:66ch}
.oracion{font-size:23px;line-height:1.4;border-left:5px solid var(--tallo);padding:4px 0 4px 20px;margin:26px 0 30px;max-width:56ch}
.nums{display:grid;grid-template-columns:repeat(3,1fr);gap:18px;margin:14px 0 18px}
.num{background:var(--suave);border-radius:8px;padding:18px 20px} .num span{display:block;font-size:42px;font-weight:700;line-height:1.1;color:var(--tallo)}
.num p{margin:6px 0 0;font-size:15.5px;color:var(--gris)} .grafico{margin:18px 0 10px;overflow-x:auto}
/* gráficos anchos (113 barras): vega-embed convierte su contenedor en inline-block y se ensancha hasta el tamaño del gráfico; se lo fija a un ancho centrado respecto de la página y el gráfico se desliza adentro si no entra */
#g-datos,#g-f1clase{display:block;box-sizing:border-box;position:relative;left:50%;transform:translateX(-50%);width:min(calc(100vw - 360px),1700px);max-width:none;overflow-x:auto;overflow-y:hidden}
#g-datos>div,#g-f1clase>div{width:max-content;margin-left:auto;margin-right:auto}
@media (max-width:860px){#g-datos,#g-f1clase{width:calc(100vw - 52px)}} .nota{font-size:15px;color:var(--gris)}
.pasos{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin:12px 0}
.paso{background:var(--suave);border-radius:8px;padding:14px 16px;border-top:4px solid var(--linea)} .paso.salida{border-top-color:var(--azul)}
.paso b{font-size:15px;color:var(--tallo)} .paso p{margin:6px 0 0;font-size:16px}
.chips{display:flex;flex-wrap:wrap;gap:8px;margin:14px 0 4px}
.chip{color:#fff;font-size:14px;font-weight:600;padding:4px 12px;border-radius:999px;text-shadow:0 0 2px rgba(0,0,0,.25)}
.cambio{display:grid;grid-template-columns:1fr 40px 1fr;gap:10px;align-items:stretch;margin:12px 0 18px}
.card{border-radius:8px;padding:14px 18px;background:var(--suave)} .card h4{margin:6px 0;font-size:18px;line-height:1.3} .card p{margin:6px 0 0;font-size:16px}
.card.vieja{border-left:5px solid var(--naranja)} .card.nueva{border-left:5px solid var(--azul)}
.card .rot{font-size:12px;letter-spacing:.08em;text-transform:uppercase;font-weight:700;color:var(--gris)}
.card.vieja h4{text-decoration:line-through;text-decoration-color:var(--naranja);text-decoration-thickness:2px}
.flecha{display:flex;align-items:center;justify-content:center;font-size:30px;color:var(--gris)}
.razones{margin:6px 0 12px;padding-left:22px} .razones li{margin:8px 0}
details{background:var(--suave);border-radius:8px;padding:0 20px;margin:18px 0} details[open]{padding-bottom:12px}
summary{cursor:pointer;font-weight:700;padding:14px 0;color:var(--tallo)} details h4{margin:16px 0 6px;font-size:17px} details p,details li{font-size:16px}
.tabla{overflow-x:auto;margin:8px 0 14px} table{border-collapse:collapse;font-size:15px;background:#fff}
th,td{border:1px solid var(--linea);padding:6px 10px;text-align:left;vertical-align:top} th{background:#efede8}
code{font-size:.9em;background:#efede8;padding:1px 5px;border-radius:4px}
.controles{display:flex;flex-wrap:wrap;gap:8px 22px;margin:18px 0 0;font-size:15px;padding:12px 16px;background:var(--suave);border-radius:8px}
.vega-bind{display:flex;align-items:center;gap:6px} .vega-bind-name{font-weight:600} .vega-bind select{font-size:15px;padding:4px 6px;max-width:260px}
.vega-bind input[type=range]{accent-color:var(--copa)}
.leyenda{display:flex;flex-wrap:wrap;gap:6px 16px;margin:12px 0 0;font-size:14px}
.leyenda span{display:inline-flex;align-items:center;gap:6px} .leyenda i{width:12px;height:12px;border-radius:50%;display:inline-block}
.audios{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin:10px 0}.audio{background:var(--suave);border-radius:8px;padding:10px 14px}.audio p{margin:0 0 6px;font-size:15px}.audio iframe{height:152px;border:0;border-radius:12px}.audio a{font-size:13px;color:var(--gris)}
#proba iframe,.proba-frame{width:100%;height:1250px;border:1px solid var(--linea);border-radius:8px;background:#fff}
footer{width:100%;max-width:1040px;margin:0 auto;padding:30px 0;color:var(--gris);font-size:14px}
.historia{display:grid;grid-template-columns:1fr 28px 1fr 28px 1fr 28px 1fr;align-items:stretch;gap:6px;margin:16px 0 8px}
.hito{background:var(--suave);border-radius:12px;padding:16px 14px;border-top:5px solid var(--linea);position:relative}
.hito.mal{border-top-color:var(--naranja);background:#fbeee7}.hito.bien{border-top-color:var(--azul);background:#e9f1fb}
.hito .n{position:absolute;top:-14px;left:12px;background:var(--tinta);color:#fff;width:26px;height:26px;border-radius:50%;text-align:center;line-height:26px;font-weight:700;font-size:14px}
.hito .ic{font-size:40px;line-height:1;margin:4px 0 8px}.hito b{display:block;font-size:17px;line-height:1.25;margin-bottom:6px}.hito p{font-size:15px;margin:0;line-height:1.4}
.flecha-h{display:flex;align-items:center;justify-content:center;font-size:26px;color:var(--gris)}
.mini-chips{display:flex;flex-wrap:wrap;gap:5px;margin-top:8px}.mini-chips span,.col-chips span{background:#fff;border:1px solid var(--linea);border-radius:999px;padding:2px 10px;font-size:13px;font-family:ui-monospace,Consolas,monospace}
.col-chips{display:flex;flex-wrap:wrap;gap:6px;margin:10px 0 4px;align-items:center;font-size:15px}
.leer{background:var(--suave);border-radius:10px;padding:14px 20px;margin:12px 0;border-left:5px solid var(--tallo)}.leer b.t{display:block;margin-bottom:6px;color:var(--tallo)}
.leer ul{margin:0;padding-left:20px}.leer li{font-size:16px;margin:4px 0;max-width:none}
.destacado{font-size:27px;line-height:1.4;background:#fbeee7;border-left:7px solid var(--naranja);border-radius:8px;padding:22px 28px;margin:24px 0;max-width:none}
.destacado strong{color:var(--naranja)}.destacado .sal{display:block;margin-top:12px;font-weight:700;color:var(--tallo)}
.trio{display:grid;grid-template-columns:1fr 30px 1fr 30px 1fr;gap:6px;margin:16px 0;align-items:stretch}
.panel{background:var(--suave);border-radius:12px;padding:16px;border-top:5px solid var(--linea)}.panel.p2{border-top-color:var(--naranja)}.panel.p3{border-top-color:var(--azul)}
.panel .k{font-size:13px;letter-spacing:.06em;text-transform:uppercase;font-weight:700;color:var(--gris)}.panel .g{font-size:30px;font-weight:700;line-height:1.1;margin:4px 0}
.panel .g small{font-size:15px;font-weight:400;color:var(--gris)}.panel p{font-size:15px;margin:8px 0 0;line-height:1.35}
.puntos{display:grid;grid-template-columns:repeat(13,1fr);gap:4px;margin:10px 0}.puntos i{aspect-ratio:1;border-radius:50%;display:block}
.pares{display:flex;flex-wrap:wrap;gap:5px;margin-top:8px}.pares span{background:#fff;border:1px solid var(--naranja);border-radius:999px;padding:1px 9px;font-size:13px;font-family:ui-monospace,Consolas,monospace}
.razones3{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin:14px 0}
.razon{background:var(--suave);border-radius:12px;padding:16px 18px}.razon .ic{font-size:30px}.razon h4{margin:4px 0 2px;font-size:18px;line-height:1.25}
.razon .big{font-size:44px;font-weight:700;line-height:1.1;color:var(--tallo)}.razon p{font-size:15px;margin:4px 0;color:var(--gris);line-height:1.35}
.fila-b{display:flex;align-items:center;gap:8px;font-size:14px;margin:6px 0}.fila-b span.l{width:104px;flex:none}.fila-b span.v{width:44px;flex:none;font-weight:700;text-align:right}
.mb{flex:1;height:14px;background:#e6e3dc;border-radius:7px;overflow:hidden}.mb>i{display:block;height:100%}
@media (max-width:860px){nav{display:none}main{margin-left:0;padding:0 16px 60px}.nums,.pasos,.razones3,.historia,.trio{grid-template-columns:1fr}.flecha-h{transform:rotate(90deg)}.cambio{grid-template-columns:1fr}.flecha{transform:rotate(90deg)}h1{font-size:32px}}
</style>
<script src="https://cdn.jsdelivr.net/npm/vega@$cdn_vega"></script>
<script src="https://cdn.jsdelivr.net/npm/vega-lite@$cdn_vl"></script>
<script src="https://cdn.jsdelivr.net/npm/vega-embed@$cdn_embed"></script>
</head><body>
<nav><div class="marca">$logo<p>GenreML 2026</p></div>
<div class="tallo"><h3>La historia</h3><ol><li><a href="#portada">El proyecto</a></li><li><a href="#datos">Los datos</a></li>
<li><a href="#hallazgos">Lo que encontramos</a></li><li><a href="#modelo">El modelo: géneros</a></li><li><a href="#familias">El cambio: géneros agrupados</a></li></ol></div>
<div class="copa"><h3>Tu turno</h3><ol><li><a href="#explora">Explorá las canciones</a></li><li><a href="#proba">Probá el modelo</a></li></ol>
<p class="copa-nota">La historia se lee en orden. Acá las preguntas las hacés vos.</p></div></nav>
<main>
$cuerpo
<footer>Ciencia de Datos · UTN FRM · 2026 · Grupo 5K10-02 · Datos: $fecha.
<br><a href="https://github.com/zabruno/genreml-entrega-4">Repositorio de Bruno Zaupa</a></footer>
</main>
<script>
const OPC = {actions: false, renderer: "canvas",
  formatLocale: {decimal: ",", thousands: ".", grouping: [3], currency: ["", " €"], percent: " %"}};
const SPECS = $specs;
const LEYENDAS = $leyendas;
const ETIQ_EJES = $etiquetas;
function pintarLeyenda(modo) {
  const el = document.getElementById("leyenda-explora");
  el.innerHTML = (LEYENDAS[modo] || []).map(function (p) {
    return '<span><i style="background:' + p[1] + '"></i>' + p[0] + '</span>'; }).join("");
}
Object.entries(SPECS).forEach(([id, s]) => vegaEmbed("#" + id, s, OPC).then(function (r) {
  if (id !== "g-explora") return;
  pintarLeyenda(r.view.signal("colorear"));
  r.view.addSignalListener("colorear", function (n, v) { pintarLeyenda(v); });
}).catch(e => { document.getElementById(id).textContent = "No se pudo dibujar el gráfico: " + e; }));
const enlaces = [...document.querySelectorAll("nav a")];
const obs = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting)
  enlaces.forEach(a => a.classList.toggle("activo", a.getAttribute("href") === "#" + e.target.id)); }), {rootMargin: "-40% 0px -55% 0px"});
document.querySelectorAll("section").forEach(s => obs.observe(s));
</script></body></html>""")

pagina = PAGINA.substitute(logo=LOGO_SVG, favicon=FAVICON,
    cuerpo=Template(CUERPO).safe_substitute(url=STREAMLIT_URL.rstrip("/")), fecha=html.escape(FECHA_DATOS), specs=SPECS,
    leyendas=json.dumps(LEYENDAS, ensure_ascii=False), etiquetas=ETIQUETAS_EJES,
    cdn_vega=CDN[0], cdn_vl=CDN[1], cdn_embed=CDN[2])

SALIDA.parent.mkdir(exist_ok=True)
SALIDA.write_text(pagina, encoding="utf-8")
print(f"Listo: {SALIDA} ({SALIDA.stat().st_size / 1e6:.1f} MB)")
