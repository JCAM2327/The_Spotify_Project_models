#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
app.py
------
Aplicación Streamlit para análisis y predicción de energía musical
basada en el pipeline ML Specialist - Spotify Music Intensity.

Carga `models/xgboost.pkl` + `models/preprocess.pkl` (generados por
`ML_Specialist/src/main.py`) y aplica exactamente el mismo preprocesamiento
de entrenamiento: relleno de nulos, LabelEncoder y StandardScaler.

Autor: José Mondragón (ML Specialist)
"""

import json
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components

# ===============================================================
# CONFIGURACIÓN DE LA PÁGINA
# ===============================================================

st.set_page_config(
    page_title="Predicción de Energía Musical (XGBoost)",
    page_icon="🎧",
    layout="wide",
)

# Evita que Chrome/Edge traduzcan la página: la traducción automática
# muta el DOM que React gestiona y provoca el crash de
# "Failed to execute 'removeChild' on 'Node'" (facebook/react#11538).
components.html(
    """
    <script>
    (function () {
      try {
        var doc = window.parent.document;
        doc.documentElement.setAttribute("lang", "es");
        doc.documentElement.setAttribute("translate", "no");
        doc.documentElement.classList.add("notranslate");
        if (!doc.querySelector('meta[name="google"]')) {
          var meta = doc.createElement("meta");
          meta.name = "google";
          meta.content = "notranslate";
          doc.head.appendChild(meta);
        }
      } catch (e) {}
    })();
    </script>
    """,
    height=0,
)

st.markdown(
    """
    <style>
    /* Fondo general (respaldo si no se lee config.toml) */
    .stApp { background-color: #f5f7fa; }

    /* Tipografía: títulos más compactos */
    h1 { letter-spacing: -0.02em; }
    h2, h3 { letter-spacing: -0.01em; }

    /* Tarjetas de métricas */
    [data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #e3e8ee;
        border-radius: 12px;
        padding: 1rem 1.25rem;
        box-shadow: 0 1px 3px rgba(15, 20, 25, 0.06);
    }

    /* Botones: verde Spotify con foco visible */
    .stButton > button {
        background-color: #1DB954;
        color: white;
        font-weight: 600;
        border-radius: 8px;
        padding: 0.5rem 2rem;
        border: none;
        transition: background-color 0.15s ease;
    }
    .stButton > button:hover {
        background-color: #1ed760;
        color: white;
    }
    .stButton > button:focus {
        box-shadow: 0 0 0 2px rgba(29, 185, 84, 0.35);
    }

    /* Pestañas: activa en verde */
    [role="tab"] { font-weight: 600; }
    [aria-selected="true"] { color: #1DB954; }

    /* Enlaces en verde de marca */
    a { color: #1DB954; }

    /* Tablas y dataframes con bordes suaves */
    [data-testid="stDataFrame"] {
        border: 1px solid #e3e8ee;
        border-radius: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ===============================================================
# CONFIGURACIÓN GLOBAL
# ===============================================================

MODELS_DIR = Path("models")
MODEL_FILE = MODELS_DIR / "xgboost.pkl"
PREPROCESS_FILE = MODELS_DIR / "preprocess.pkl"
RESULTADOS_FILE = Path("reports") / "resultados_modelos.json"

GENRES_FALLBACK = [
    "Rock", "Pop", "Electronic", "Hip-Hop", "Jazz",
    "Classical", "Country", "R&B", "Latin", "Other",
]


@st.cache_resource
def cargar_modelo_y_preproceso():
    """Carga el modelo y los artefactos de preprocesamiento (con caché)."""
    if not MODEL_FILE.exists() or not PREPROCESS_FILE.exists():
        return None, None
    modelo = joblib.load(MODEL_FILE)
    prep = joblib.load(PREPROCESS_FILE)
    return modelo, prep


@st.cache_data
def cargar_metricas():
    """Lee las métricas reales del último entrenamiento."""
    if not RESULTADOS_FILE.exists():
        return None
    with open(RESULTADOS_FILE, encoding="utf-8") as fh:
        return json.load(fh)


def interpretar_energia(valor):
    """Devuelve etiqueta y color según el valor de energía."""
    if valor >= 0.8:
        return "Muy Alta", "#FF4B4B"
    elif valor >= 0.6:
        return "Alta", "#FFA500"
    elif valor >= 0.4:
        return "Media", "#FFD700"
    elif valor >= 0.2:
        return "Baja", "#90EE90"
    else:
        return "Muy Baja", "#87CEEB"


# Paleta de marca para todos los gráficos
PALETA_MARCA = ["#1DB954", "#0f1419", "#90a4ae", "#ff9800", "#7e57c2"]
ESCALA_VERDE = ["#d9f2e3", "#1DB954", "#0a6b34"]


def estilo_grafico(fig, height=380):
    """Aplica tema limpio y altura fija consistente a un gráfico Plotly."""
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#0f1419", size=13),
        margin=dict(l=10, r=10, t=44, b=10),
        colorway=PALETA_MARCA,
        hoverlabel=dict(bgcolor="#ffffff", font_color="#0f1419"),
    )
    fig.update_xaxes(gridcolor="#e8edf2", zeroline=False)
    fig.update_yaxes(gridcolor="#e8edf2", zeroline=False)
    return fig


def predecir(df_crudo, modelo, prep):
    """
    Aplica el preprocesamiento de entrenamiento a datos crudos y predice.
    Orden idéntico al de `preparar_pipeline_completo`: relleno → encode → escala.
    """
    X = df_crudo.copy()
    features = prep["features"]
    encoders = prep.get("encoders", {}) or {}
    fill = prep.get("fill", {}) or {}

    # 1. Numéricos crudos → numéricos (puede haber strings en el CSV)
    for col in features:
        if col not in encoders:
            X[col] = pd.to_numeric(X[col], errors="coerce")

    # 2. Relleno con los valores guardados del entrenamiento
    for col in features:
        if col in X.columns:
            valor = fill.get(col, 0)
            if X[col].isna().any():
                X[col] = X[col].fillna(valor)

    # 3. Codificación de categóricas (mismo LabelEncoder del entrenamiento)
    avisos = []
    for col, le in encoders.items():
        if col not in X.columns:
            continue
        serie = X[col].astype(str)
        desconocidos = ~serie.isin(le.classes_)
        if desconocidos.any():
            fallback = "Other" if "Other" in le.classes_ else le.classes_[0]
            n = int(desconocidos.sum())
            serie = serie.where(~desconocidos, fallback)
            avisos.append(f"{n} valor(es) de `{col}` desconocidos → `{fallback}`")
        X[col] = le.transform(serie)

    # 4. Selección y escala con el StandardScaler del entrenamiento
    X = X[features]
    scaler = prep["scaler"]
    if scaler is not None:
        columnas_escalar = list(scaler.feature_names_in_)
        X[columnas_escalar] = scaler.transform(X[columnas_escalar])

    # 5. Orden de columnas exacto con el que se entrenó el modelo
    X = X[list(modelo.feature_names_in_)]
    return modelo.predict(X), avisos


# ===============================================================
# CARGA DE ARTEFACTOS
# ===============================================================

modelo, prep = cargar_modelo_y_preproceso()

st.title("Predictor de Energía Musical - XGBoost")
st.markdown("### Proyecto ML Specialist | Spotify Music Intensity")
st.markdown("---")

if modelo is None or prep is None:
    st.error("No se encontró el modelo entrenado (`models/xgboost.pkl`) o el preprocesamiento (`models/preprocess.pkl`).")
    st.info(
        "Ejecuta primero `python \"ML_Specialist/src/carga_dataset.py\"` y "
        "`python \"ML_Specialist/src/main.py\"` desde la raíz del repositorio "
        "para descargar los datos y entrenar."
    )
    st.stop()

# ===============================================================
# INFORMACIÓN DEL MODELO (métricas reales del último entrenamiento)
# ===============================================================

metricas = cargar_metricas()

col1, col2, col3, col4 = st.columns(4)
if metricas and "XGBoost" in metricas:
    xgb = metricas["XGBoost"]
    col1.metric("R²", f"{xgb['R²']:.3f}")
    col2.metric("MAE", f"{xgb['MAE']:.3f}")
    col3.metric("RMSE", f"{xgb['RMSE']:.3f}")
    col4.metric("CV Std", f"±{xgb['R²_CV_std']:.4f}")
    st.info(
        "XGBoost fue el modelo con mejor desempeño global en el último "
        f"entrenamiento (R² = {xgb['R²']:.3f}, MAE = {xgb['MAE']:.3f})."
    )
else:
    st.caption("Métricas no disponibles: `reports/resultados_modelos.json` no encontrado.")

# ===============================================================
# ENTRADA DE DATOS
# ===============================================================

st.header("1. Ingreso de Datos")

tab1, tab2 = st.tabs(["Subir CSV", "Entrada Manual"])

df = None

with tab1:
    archivo = st.file_uploader("Sube tu archivo CSV con canciones", type=["csv"])
    if archivo:
        st.session_state["df_entrada"] = pd.read_csv(archivo)
        st.session_state["origen_df"] = f"CSV: {archivo.name}"
        st.success(f"Archivo cargado: {len(st.session_state['df_entrada']):,} canciones")
        st.dataframe(st.session_state["df_entrada"].head(5), width="stretch")

with tab2:
    st.write("Ingresar una canción manualmente")
    generos = list(prep.get("encoders", {}).get("main_genre").classes_) if prep.get("encoders", {}).get("main_genre") else GENRES_FALLBACK
    c1, c2 = st.columns(2)
    with c1:
        track = st.text_input("Nombre", "Mi Canción Nueva")
        artist = st.text_input("Artista", "Artista Ejemplo")
        dance = st.slider("Danceability", 0.0, 1.0, 0.75, 0.01)
        loud = st.slider("Loudness (dB)", -60.0, 0.0, -5.0, 0.1)
    with c2:
        val = st.slider("Valence", 0.0, 1.0, 0.68, 0.01)
        tempo = st.number_input("Tempo (BPM)", 40, 250, 128)
        year = st.number_input("Año", 1960, 2025, 2024)
    genre = st.selectbox("Género musical", generos)

    if st.button("Agregar canción manual"):
        st.session_state["df_entrada"] = pd.DataFrame([{
            "track_name": track,
            "artist_name": artist,
            "danceability": dance,
            "loudness": loud,
            "valence": val,
            "tempo": tempo,
            "release_year": year,
            "main_genre": genre,
        }])
        st.session_state["origen_df"] = "entrada manual"
        st.success("Canción agregada correctamente")
        st.dataframe(st.session_state["df_entrada"], width="stretch")

df = st.session_state.get("df_entrada")
if df is not None:
    st.caption(f"Datos listos: **{st.session_state.get('origen_df', '')}**")

# ===============================================================
# PREDICCIÓN
# ===============================================================

st.markdown("---")
st.header("2. Predicción de Energía")

if df is not None:
    if st.button("Generar Predicción", width="stretch"):
        try:
            with st.spinner("Calculando predicción..."):
                pred, avisos = predecir(df, modelo, prep)
            for aviso in avisos:
                st.warning(aviso)

            df = df.copy()
            df["energy_predicted"] = pred
            df["nivel_energia"] = [interpretar_energia(p)[0] for p in pred]

            st.success("✓ Predicciones generadas correctamente")
            columnas_a_mostrar = [
                c for c in ["track_name", "artist_name", "energy_predicted", "nivel_energia"]
                if c in df.columns
            ]
            st.dataframe(df[columnas_a_mostrar], width="stretch")

            # =========================================================
            # VISUALIZACIONES ANALÍTICAS
            # =========================================================
            st.markdown("---")
            st.header("3. Visualizaciones Analíticas")

            fig_hist = px.histogram(
                df, x="energy_predicted", nbins=30,
                title="Distribución de Energía Predicha",
                color_discrete_sequence=["#1DB954"],
            )
            st.plotly_chart(estilo_grafico(fig_hist), width="stretch")

            if "main_genre" in df.columns:
                df_gen = df.copy()
                if df_gen["main_genre"].dtype != "object":
                    inverso = {v: k for k, v in enumerate(generos)}
                    df_gen["main_genre"] = df_gen["main_genre"].map(
                        lambda x: inverso.get(x, x)
                    )
                fig_gen = px.bar(
                    df_gen.groupby("main_genre")["energy_predicted"].mean().reset_index(),
                    x="main_genre", y="energy_predicted",
                    color="energy_predicted", color_continuous_scale=ESCALA_VERDE,
                    title="Promedio de Energía por Género",
                )
                st.plotly_chart(estilo_grafico(fig_gen), width="stretch")

            if "release_year" in df.columns:
                fig_line = px.line(
                    df.groupby("release_year")["energy_predicted"].mean().reset_index(),
                    x="release_year", y="energy_predicted",
                    title="Tendencia Temporal de Energía Musical",
                    markers=True,
                )
                fig_line.update_traces(line_color="#1DB954", line_width=3)
                st.plotly_chart(estilo_grafico(fig_line), width="stretch")

            # =========================================================
            # INTERPRETACIÓN AUTOMÁTICA
            # =========================================================
            st.markdown("---")
            st.header("4. Interpretación Automática")
            promedio = df["energy_predicted"].mean()
            etiqueta, _ = interpretar_energia(promedio)
            st.markdown(f"**Nivel promedio de energía:** {etiqueta} ({promedio:.3f})")

            if promedio > 0.7:
                st.success("Tu dataset contiene canciones mayormente intensas y enérgicas.")
            elif promedio < 0.4:
                st.info("Tu dataset tiene tendencia hacia canciones más suaves y relajadas.")
            else:
                st.warning("Tu dataset es balanceado en intensidad musical.")

        except Exception as e:
            st.error(f"No se pudo generar la predicción: {e}")
else:
    st.info("👆 Sube un archivo CSV o ingresa una canción manualmente para comenzar.")

# ===============================================================
# FOOTER
# ===============================================================

st.markdown("---")
st.markdown(
    """
    <div style='text-align:center;color:#8a94a6;font-size:0.85rem;padding:1rem 0 2.5rem;'>
        ⚡ Predictor de Energía Musical · Proyecto ML Specialist — Spotify Intensity Analysis
    </div>
    """,
    unsafe_allow_html=True,
)
