"""Probá el modelo: el usuario arma una canción y ve qué género agrupado y qué género le asigna el Random Forest de la Entrega 3.
Correr en local:  streamlit run app_streamlit.py"""
import altair as alt
import pandas as pd
import streamlit as st

from modelo_app import COLOR_FAMILIA, ModeloGeneros, etiqueta_familia

OSCURO, AZUL, GRIS = "#1d4e89", "#2a78d6", "#b9bcc2"   # mismos colores que la página: azul oscuro = género, azul = género agrupado
NOTAS = ["Do", "Do♯", "Re", "Re♯", "Mi", "Fa", "Fa♯", "Sol", "Sol♯", "La", "La♯", "Si"]
ETIQUETAS = {"danceability": "Bailabilidad", "energy": "Energía", "loudness": "Volumen (dB)",
             "speechiness": "Presencia de habla", "acousticness": "Acústica", "instrumentalness": "Instrumental",
             "liveness": "En vivo", "valence": "Positividad (valence)", "tempo": "Tempo (BPM)",
             "duration_ms": "Duración (segundos)"}

st.set_page_config(page_title="Probá el modelo · GenreML", layout="wide")


@st.cache_resource
def cargar():
    return ModeloGeneros()


m = cargar()
meta = m.meta


def volver_a_la_mediana():
    for c, (_, _, med) in m.rangos.items():
        if c == "duration_ms":
            st.session_state[c] = round(med / 1000)
        elif c in ("key", "mode"):
            st.session_state[c] = int(med)
        else:
            st.session_state[c] = float(med)


st.title("Armá una canción y mirá qué género agrupado y qué género le daría el modelo")
st.caption(f"El género exacto se elige entre {len(m.clases)}; el género agrupado, entre {len(m.codigos_familia)} más amplios. "
           f"En el test el modelo acierta el género exacto el {meta['accuracy_test']:.1%} de las veces y el género agrupado el "
           f"{meta['familias_test']['k10']['accuracy']:.1%}. Cada deslizador va del mínimo al máximo que vio el entrenamiento.")

izq, der = st.columns([1, 1.15])
valores = {}
with izq:
    st.button("Volver a la mediana", on_click=volver_a_la_mediana)
    for c in ["danceability", "energy", "speechiness", "acousticness", "instrumentalness", "liveness", "valence"]:
        lo, hi, med = m.rangos[c]
        valores[c] = st.slider(ETIQUETAS[c], float(lo), float(hi), float(med), step=0.01, key=c)
    lo, hi, med = m.rangos["loudness"]
    valores["loudness"] = st.slider(ETIQUETAS["loudness"], float(lo), float(hi), float(med), step=0.1, key="loudness")
    lo, hi, med = m.rangos["tempo"]
    valores["tempo"] = st.slider(ETIQUETAS["tempo"], float(lo), float(hi), float(med), step=0.5, key="tempo")
    lo, hi, med = m.rangos["duration_ms"]
    segundos = st.slider(ETIQUETAS["duration_ms"], int(-(-lo // 1000)), int(hi // 1000), int(med // 1000), key="duration_ms")
    valores["duration_ms"] = segundos * 1000
    nota = st.selectbox("Tono (key)", m.pre["key"], format_func=lambda k: NOTAS[int(k)], index=int(m.rangos["key"][2]), key="key")
    modo = st.radio("Modo", m.pre["mode"], format_func=lambda k: "Mayor" if k == 1 else "Menor", horizontal=True, key="mode")
    valores["key"], valores["mode"] = nota, modo

with der:
    raros = m.fuera_de_rango(valores)
    if raros:   # los deslizadores lo impiden; queda por si se carga un caso por otra vía
        st.warning("El modelo nunca vio valores así en: " + ", ".join(raros) + ". La predicción no es confiable.")
    if valores["tempo"] == 0:
        st.info("Tempo 0 significa «sin tempo detectado»: el modelo lo reemplaza por la mediana del entrenamiento.")

    p = pd.Series(m.probabilidades(valores), index=m.clases).sort_values(ascending=False)
    fam = pd.Series(m.probabilidades_familia(p.reindex(m.clases).to_numpy()),
                    index=[etiqueta_familia(c) for c in m.codigos_familia]).sort_values(ascending=False)
    fam = fam.rename_axis("familia").reset_index(name="probabilidad")
    fam["posicion"] = ["1.º"] + [""] * (len(fam) - 1)
    r = m.resumen_familias()

    # ---- el género agrupado y el género, juntos
    st.subheader(f"Género agrupado más probable: {fam.familia[0]} ({fam.probabilidad[0]:.0%})")
    st.write(f"Los géneros agrupados reúnen géneros que suenan parecido (k-means, k = {len(fam)}). La probabilidad de cada uno es la suma de la de sus "
             f"géneros: no es otro modelo. En validación cruzada el género agrupado más probable acierta el {r['accuracy']:.0%} de las canciones "
             f"(el piso, contestar siempre el género agrupado más grande, es {r['piso']:.0%}).")
    barras_f = alt.Chart(fam).mark_bar(cornerRadiusEnd=4).encode(
        y=alt.Y("familia:N", sort=fam.familia.tolist(), title=None, axis=alt.Axis(labelLimit=320)),
        x=alt.X("probabilidad:Q", axis=alt.Axis(format="%"), title="Probabilidad del género agrupado"),
        color=alt.condition(alt.datum.posicion == "1.º", alt.value(AZUL), alt.value(GRIS)),
        tooltip=[alt.Tooltip("familia:N", title="Género agrupado"), alt.Tooltip("probabilidad:Q", title="Probabilidad", format=".1%")])
    etiquetas_f = barras_f.mark_text(align="left", dx=4).encode(text=alt.Text("probabilidad:Q", format=".0%"), color=alt.value("#1a1a1a"))
    st.altair_chart((barras_f + etiquetas_f).properties(height=300), width="stretch")

    st.divider()
    top = p.head(5).rename_axis("genero").reset_index(name="probabilidad")
    top["posicion"] = ["1.º"] + [""] * 4
    top["etiqueta"] = [f"{g} · {etiqueta_familia(m.familia_de[g])}" for g in top.genero]    # cada género, con su género agrupado
    st.subheader(f"Género más probable: {top.genero[0]} ({top.probabilidad[0]:.0%})")
    st.write(f"Pertenece al género agrupado «{etiqueta_familia(m.familia_de[top.genero[0]])}». Entre las tres primeras respuestas: {', '.join(top.genero[:3])}, "
             f"que suman {top.probabilidad[:3].sum():.0%}. Con {len(m.clases)} géneros, acertar al azar es {1 / len(m.clases):.1%}: una probabilidad del 20 % ya es mucha.")
    barras = alt.Chart(top).mark_bar(cornerRadiusEnd=4).encode(
        y=alt.Y("etiqueta:N", sort=top.etiqueta.tolist(), title=None, axis=alt.Axis(labelLimit=360)),
        x=alt.X("probabilidad:Q", axis=alt.Axis(format="%"), title="Probabilidad que le da el modelo"),
        color=alt.condition(alt.datum.posicion == "1.º", alt.value(OSCURO), alt.value(GRIS)),
        tooltip=[alt.Tooltip("genero:N", title="Género"), alt.Tooltip("probabilidad:Q", title="Probabilidad", format=".1%")])
    etiquetas = barras.mark_text(align="left", dx=4).encode(text=alt.Text("probabilidad:Q", format=".0%"), color=alt.value("#1a1a1a"))
    st.altair_chart((barras + etiquetas).properties(height=230), width="stretch")
    st.caption("Las probabilidades salen del promedio de los 100 árboles del bosque. El modelo recibe las mismas 12 columnas "
               "que en el notebook (sin time_signature) y el mismo preprocesamiento.")
