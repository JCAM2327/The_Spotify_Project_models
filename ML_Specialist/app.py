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
from io import BytesIO
from pathlib import Path
from string import Template

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components

# ===============================================================
# CONFIGURACIÓN DE LA PÁGINA
# ===============================================================

st.set_page_config(
    page_title="¿Qué tan intensa es una canción?",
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

# ===============================================================
# TEMA CLARO / OSCURO
# ===============================================================

if "tema" not in st.session_state:
    consulta = st.query_params.get("tema", "").lower()
    if consulta == "claro":
        st.session_state.tema = "Claro"
    else:
        # Dark-first: arranca en oscuro; ?tema=claro fuerza el tema claro.
        st.session_state.tema = "Oscuro"

TEMA_OSCURO = st.session_state.tema == "Oscuro"

CSS_BASE = Template(
    """
    <style>
    /* Tipografía: títulos más compactos */
    h1 { letter-spacing: -0.02em; }
    h2, h3 { letter-spacing: -0.01em; }

    /* Tarjetas de métricas (protagonistas del dashboard) */
    [data-testid="stMetric"] {
        background: $card;
        border: 1px solid $border;
        border-radius: 14px;
        padding: 1.15rem 1.35rem;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.12);
    }
    [data-testid="stMetric"] label,
    [data-testid="stMetricLabel"] {
        color: $muted !important;
        font-weight: 600;
        letter-spacing: 0.02em;
    }
    [data-testid="stMetric"] [data-testid="stMetricValue"],
    [data-testid="stMetricValue"],
    [data-testid="stMetric"] .stMetricValue {
        color: $text !important;
        font-weight: 700;
        font-variant-numeric: tabular-nums;
    }

    /* Botones: verde Spotify con texto oscuro (contraste AA) */
    .stButton > button {
        background-color: #1DB954;
        color: #08281a;
        font-weight: 700;
        border-radius: 8px;
        padding: 0.5rem 2rem;
        border: none;
        transition: background-color 0.15s ease;
    }
    .stButton > button:hover {
        background-color: #1ed760;
        color: #08281a;
    }
    .stButton > button:focus {
        box-shadow: 0 0 0 2px rgba(29, 185, 84, 0.35);
    }

    /* Pestañas: activa en verde de acento */
    [role="tab"] { font-weight: 600; color: $muted !important; }
    [aria-selected="true"] { color: $accent !important; }
    [role="tablist"] { border-color: $border !important; }

    /* Enlaces en verde de acento (legible en ambos temas) */
    a { color: $accent !important; }

    /* Footer legible en ambos temas */
    div[style*="text-align"] {
        color: $muted !important;
    }

    /* Tablas y dataframes con bordes suaves */
    [data-testid="stDataFrame"] {
        border: 1px solid $border;
        border-radius: 8px;
        overflow: hidden;
    }

    /* Separadores */
    hr { border-color: $border !important; }

    /* Tarjeta de hallazgo (sección 4) */
    .p-hallazgo {
        background: $card;
        border: 1px solid $border;
        border-left: 4px solid #1DB954;
        border-radius: 14px;
        padding: 1.1rem 1.4rem;
        margin: 0.4rem 0 0.9rem;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.08);
    }
    .p-hallazgo-eyebrow {
        font-size: 0.7rem;
        font-weight: 800;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: $accent;
        margin-bottom: 0.45rem;
    }
    .p-hallazgo-valor {
        color: $text;
        font-size: 1.15rem;
        font-weight: 700;
        line-height: 1.35;
    }
    .p-hallazgo-num {
        color: $accent;
        margin-left: 0.5rem;
        font-variant-numeric: tabular-nums;
    }
    .p-hallazgo-rango {
        color: $muted;
        font-size: 0.8rem;
        font-weight: 600;
        margin-left: 0.4rem;
    }
    .p-scale {
        position: relative;
        margin-top: 1.1rem;
        height: 12px;
    }
    .p-scale-track {
        height: 12px;
        border-radius: 999px;
        background: linear-gradient(
            90deg,
            #87CEEB 0%, #87CEEB 20%,
            #90EE90 20%, #90EE90 40%,
            #FFD700 40%, #FFD700 60%,
            #FFA500 60%, #FFA500 80%,
            #FF4B4B 80%, #FF4B4B 100%
        );
    }
    .p-scale-marker {
        position: absolute;
        top: -4px;
        width: 4px;
        height: 20px;
        background: $text;
        border: 2px solid $card;
        border-radius: 3px;
        transform: translateX(-50%);
        box-shadow: 0 0 0 1px $border;
    }
    .p-scale-ticks {
        display: flex;
        justify-content: space-between;
        margin-top: 0.45rem;
        font-size: 0.68rem;
        color: $muted;
        font-weight: 600;
    }
    .p-hallazgo-conteo {
        margin-top: 0.8rem;
        font-size: 0.84rem;
        color: $text;
        line-height: 1.5;
    }
    .p-hallazgo-conteo strong { color: $accent; }

    /* Responsive */
    @media (max-width: 700px) {
        [data-testid="stHorizontalBlock"] { flex-wrap: wrap !important; }
        [data-testid="stColumn"] {
            min-width: 100% !important;
            flex: 1 1 100% !important;
        }
        .p-hallazgo { padding: 0.9rem 1rem; }
        .p-hallazgo-valor { font-size: 1rem; }
        .p-scale-ticks { font-size: 0.6rem; }
        .p-hallazgo-conteo { font-size: 0.78rem; }
    }

    /* Ajustes solo en modo oscuro */
    $extra
    </style>
    """
)

CSS_DARK_EXTRA = """
    .stApp { background-color: #0a0a0a !important; color: #e6e9ee !important; }
    /* Barra superior / toolbar: sin franja clara que parezca encabezado */
    header[data-testid="stHeader"],
    header[data-testid="stHeader"] > div,
    [data-testid="stDecoration"],
    [data-testid="stDecoration"] > div,
    .stApp > header,
    .stApp > header > div {
        background: #0a0a0a !important;
        background-color: #0a0a0a !important;
        border-bottom: none !important;
        box-shadow: none !important;
    }
    [data-testid="stMain"],
    [data-testid="stMainBlockContainer"],
    [data-testid="stAppViewBlockContainer"],
    [data-testid="stVerticalBlock"],
    [data-testid="stVerticalBlock"] > div {
        background: transparent !important;
        background-color: transparent !important;
    }
    [data-testid="stToolbar"],
    [data-testid="stDeployHeader"],
    [data-testid="stStatusWidget"] {
        background: #0a0a0a !important;
        background-color: #0a0a0a !important;
    }

    /* Texto general */
    .stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3,
    .stApp h4, .stApp h5, .stApp h6, .stApp legend {
        color: #e6e9ee !important;
    }
    /* Botones primarios: el <p> del label hereda el verde con texto oscuro */
    .stApp .stButton > button p,
    .stApp .stButton > button {
        color: #08281a !important;
    }
    [data-testid="stMarkdownCaption"], [data-testid="stCaptionContainer"] {
        color: #93a4b8 !important;
    }
    .stApp small { color: #93a4b8 !important; }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #0d141c !important;
        border-right: 1px solid #1a2430;
    }
    [data-testid="stSidebar"] .stMarkdown p,
    [data-testid="stSidebar"] label { color: #cbd5e1 !important; }

    /* Iconos de material (chevrons de sidebar/header) */
    [data-testid="stIconMaterial"] { color: #93a4b8 !important; }
    [data-testid="stSidebar"] [data-testid="stIconMaterial"] { color: #93a4b8 !important; }
    [data-testid="stSidebarCollapseButton"] span,
    [data-testid="stBaseButton-headerNoPadding"] span { color: #93a4b8 !important; }
    [data-testid="stSidebarCollapseButton"] svg,
    [data-testid="stBaseButton-headerNoPadding"] svg {
        color: #93a4b8 !important;
        stroke: currentColor !important;
    }

    /* Alertas e información */
    [data-testid="stAlertContainer"],
    [data-testid="stAlert"],
    [data-testid="stAlert"] > div {
        background-color: #141c26 !important;
        border-color: #1e2a36 !important;
    }
    [data-testid="stAlert"] {
        color: #e6e9ee !important;
        border: 1px solid #2a3846 !important;
    }
    [data-testid="stAlert"] p,
    [data-testid="stAlert"] span,
    [data-testid="stAlert"] [data-testid="stMarkdownContainer"] {
        color: #e6e9ee !important;
    }

    /* Inputs de formulario */
    [data-baseweb="input"], [data-baseweb="textarea"] {
        background-color: #16202c !important;
        border-color: #2a3846 !important;
    }
    [data-baseweb="input"] input, [data-baseweb="textarea"] textarea {
        color: #e6e9ee !important;
    }
    [data-baseweb="select"] > div {
        background-color: #16202c !important;
        border-color: #2a3846 !important;
        color: #e6e9ee !important;
    }
    [data-baseweb="select"] input { color: #e6e9ee !important; }
    [role="listbox"] {
        background-color: #16202c !important;
        border-color: #2a3846 !important;
    }
    [role="option"] { color: #e6e9ee !important; }
    [role="option"]:hover, [role="option"][aria-selected="true"] {
        background-color: #1e293b !important;
    }

    /* Slider */
    [data-baseweb="slider"] [data-baseweb="thumb"] { background-color: #1DB954 !important; }
    [data-baseweb="slider"] div[role="presentation"] { background-color: #334155 !important; }

    /* File uploader */
    [data-testid="stFileUploader"] {
        background-color: #16202c !important;
        border-color: #2a3846 !important;
    }
    [data-testid="stFileUploader"] section {
        background-color: #0f1419 !important;
        border-color: #475569 !important;
    }
    [data-testid="stFileUploader"] p, [data-testid="stFileUploader"] span,
    [data-testid="stFileUploader"] small { color: #93a4b8 !important; }

    /* Botones secundarios (descargas, subir archivos) */
    [data-testid="stDownloadButton"] > button,
    [data-testid="stFileUploader"] button {
        background-color: #1e293b !important;
        color: #e6e9ee !important;
        border: 1px solid #334155 !important;
    }
    [data-testid="stDownloadButton"] > button:hover,
    [data-testid="stFileUploader"] button:hover {
        background-color: #273449 !important;
        color: #ffffff !important;
        border-color: #475569 !important;
    }

    /* Expanders */
    [data-testid="stExpander"] {
        background-color: #16202c !important;
        border: 1px solid #2a3846 !important;
    }
    [data-testid="stExpander"] summary { color: #e6e9ee !important; }

    /* Dataframes / tablas */
    [data-testid="stDataFrame"],
    [data-testid="stTable"] {
        background-color: #16202c !important;
    }
    [data-testid="stDataFrame"] .glide-data-editor {
        background-color: #16202c !important;
    }
    [data-testid="stDataFrame"] [role="row"],
    [data-testid="stDataFrame"] [role="columnheader"],
    [data-testid="stDataFrame"] [role="gridcell"] {
        color: #e6e9ee !important;
    }

    /* Código en línea */
    .stApp code {
        background-color: #1b2735 !important;
        color: #a7f3d0 !important;
    }

    /* Footer */
    [data-testid="stMarkdown"] div[style*="text-align:center"] {
        color: #64748b !important;
    }
"""


def css_tema(oscuro: bool) -> str:
    if oscuro:
        # Tokens dark-first: fondo casi negro, surfaces suaves, acento Spotify.
        return CSS_BASE.safe_substitute(
            card="#121a24",
            border="#1e2a36",
            text="#f1f5f9",
            muted="#94a3b8",
            accent="#1ed760",
            extra=CSS_DARK_EXTRA,
        )
    return CSS_BASE.safe_substitute(
        card="#ffffff",
        border="#e3e8ee",
        text="#0f1419",
        muted="#5b6575",
        accent="#0f7a3d",
        extra="",
    )


st.markdown(css_tema(TEMA_OSCURO), unsafe_allow_html=True)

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

DESCRIPCION_MODELOS = {
    "Regresión Lineal": "Baseline lineal: simple e interpretable, pero solo captura relaciones proporcionales.",
    "Random Forest": "Promedio de muchos árboles de decisión: captura relaciones no linealidad sin tanta finura.",
    "XGBoost": "Boosting por gradientes: corrige los errores de los árboles anteriores; mejor R² y el más estable.",
}


def ruta_muestra() -> Path | None:
    """Localiza el CSV de ejemplo con independencia del directorio de trabajo."""
    for base in (Path("."), Path("ML_Specialist")):
        candidata = base / "ejemplos" / "canciones_ejemplo.csv"
        if candidata.exists():
            return candidata
    return None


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


@st.cache_data
def cargar_muestra_bytes():
    ruta = ruta_muestra()
    if ruta is None:
        return None
    return ruta.read_bytes()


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


# Paleta de marca para todos los gráficos (según tema activo)
PALETA_CLARO = ["#1DB954", "#0f1419", "#90a4ae", "#ff9800", "#7e57c2"]
PALETA_OSCURO = ["#1DB954", "#5eead4", "#90a4ae", "#ff9800", "#7e57c2"]
ESCALA_VERDE = ["#d9f2e3", "#1DB954", "#0a6b34"]


def estilo_grafico(fig, oscuro=False, height=380):
    """Aplica tema (claro/oscuro) y altura fija consistente a un gráfico Plotly."""
    texto = "#e6e9ee" if oscuro else "#0f1419"
    rejilla = "#2a3846" if oscuro else "#e8edf2"
    hover_bg = "#16202c" if oscuro else "#ffffff"
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=texto, size=13),
        margin=dict(l=10, r=10, t=44, b=10),
        colorway=PALETA_OSCURO if oscuro else PALETA_CLARO,
        hoverlabel=dict(bgcolor=hover_bg, font_color=texto),
        title_font_color=texto,
    )
    tick = dict(color=texto)
    fig.update_xaxes(gridcolor=rejilla, zeroline=False, tickfont=tick, title_font=tick, color=texto)
    fig.update_yaxes(gridcolor=rejilla, zeroline=False, tickfont=tick, title_font=tick, color=texto)
    fig.update_coloraxes(colorbar=dict(tickfont=tick))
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
# BARRA LATERAL
# ===============================================================

with st.sidebar:
    st.markdown("### Apariencia")
    st.radio("Modo de visualización", ["Claro", "Oscuro"], key="tema", horizontal=True)
    st.caption("Predicción de intensidad musical · XGBoost")
    st.caption(
        "La primera carga puede tardar unos segundos: la app gratuita se duerme "
        "cuando nadie la visita."
    )
    st.markdown("[Código en GitHub](https://github.com/JCAM2327/The_Spotify_Project_models)")

# ===============================================================
# CARGA DE ARTEFACTOS
# ===============================================================

with st.spinner("Preparando el modelo... puede tardar unos segundos la primera vez."):
    modelo, prep = cargar_modelo_y_preproceso()

st.title("¿Qué tan intensa puede sonar una canción?")
st.markdown(
    "Esta app estima la **energía** (intensidad) de una canción en una escala de "
    "**0 a 10** a partir de 6 de sus características. Elige una canción de ejemplo "
    "o escribe la tuya y presiona **Predecir**."
)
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
# CÓMO FUNCIONA (lenguaje simple)
# ===============================================================

metricas = cargar_metricas()

st.header("¿Cómo funciona?")
st.markdown(
    """
    1. **Eliges una canción:** usa el ejemplo que ya está cargado, sube un archivo
       con varias canciones o escribe los datos de una a mano.
    2. **Presionas Predecir:** el modelo mira 6 características (bailabilidad,
       volumen, ánimo, ritmo, año y género) y estima qué tan intensa es.
    3. **Ves el resultado:** un puntaje de **0 a 10** y una categoría fácil de
       leer, desde *muy suave* hasta *muy intensa*.
    """
)
st.caption(
    "Detrás hay un modelo de machine learning (XGBoost) entrenado con miles de "
    "canciones. Si quieres ver cómo se entrenó, el código está en "
    "[GitHub](https://github.com/JCAM2327/The_Spotify_Project_models)."
)

st.markdown("---")

# ===============================================================
# ENTRADA DE DATOS
# ===============================================================

st.header("1. Ingreso de Datos")

# Ejemplo precargado: la app siempre arranca con datos listos para predecir
# sin que el visitante tenga que subir nada ni entender la interfaz.
if "df_entrada" not in st.session_state:
    muestra_inicial = cargar_muestra_bytes()
    if muestra_inicial is not None:
        st.session_state["df_entrada"] = pd.read_csv(BytesIO(muestra_inicial))
        st.session_state["origen_df"] = "dataset de ejemplo (listo para probar)"

tab1, tab2, tab3 = st.tabs(["Subir CSV", "Dataset de ejemplo", "Entrada Manual"])

df = None

with tab1:
    archivo = st.file_uploader("Sube tu archivo CSV con canciones", type=["csv"])
    st.caption(
        "Columnas mínimas: `danceability`, `loudness`, `valence`, `tempo`, "
        "`release_year`, `main_genre`. Opcional: `track_name`, `artist_name` (para "
        "identificar) y `energy` (valor real, para comparar con la predicción)."
    )
    if archivo:
        st.session_state["df_entrada"] = pd.read_csv(archivo)
        st.session_state["origen_df"] = f"CSV: {archivo.name}"
        st.success(f"Archivo cargado: {len(st.session_state['df_entrada']):,} canciones")
        st.dataframe(st.session_state["df_entrada"].head(5), width="stretch")

with tab2:
    st.markdown(
        "Prueba la app sin subir archivos: **40 canciones reales** del dataset "
        "de entrenamiento, con los 10 géneros representados y energías de extremos "
        "distintos (0.02 a 0.99)."
    )
    muestra_bytes = cargar_muestra_bytes()
    if muestra_bytes is None:
        st.warning("No se encontró `ML_Specialist/ejemplos/canciones_ejemplo.csv`.")
    else:
        b1, b2 = st.columns(2)
        with b1:
            if st.button("Cargar dataset de ejemplo"):
                st.session_state["df_entrada"] = pd.read_csv(BytesIO(muestra_bytes))
                st.session_state["origen_df"] = "dataset de ejemplo"
                st.success("Ejemplo cargado: 40 canciones listas para predecir")
        with b2:
            st.download_button(
                "Descargar CSV de ejemplo",
                data=muestra_bytes,
                file_name="canciones_ejemplo.csv",
                mime="text/csv",
            )
        st.caption(
            "Columnas: `track_name`, `artist_name`, `energy` (valor real), "
            "`danceability`, `loudness`, `valence`, `tempo`, `release_year`, `main_genre`."
        )

with tab3:
    st.write("Ingresar una canción manualmente")
    generos = list(prep.get("encoders", {}).get("main_genre").classes_) if prep.get("encoders", {}).get("main_genre") else GENRES_FALLBACK
    c1, c2 = st.columns(2)
    with c1:
        track = st.text_input("Nombre", "Mi Canción Nueva")
        artist = st.text_input("Artista", "Artista Ejemplo")
        dance = st.slider(
            "Bailabilidad", 0.0, 1.0, 0.75, 0.01,
            help="Qué tan bailable es la canción (0 = nada bailable, 1 = muy bailable).",
        )
        loud = st.slider(
            "Volumen (dB)", -60.0, 0.0, -5.0, 0.1,
            help="Qué tan fuerte suena: más cercano a 0 = más fuerte.",
        )
    with c2:
        val = st.slider(
            "Ánimo (valence)", 0.0, 1.0, 0.68, 0.01,
            help="Qué tan alegre o melancólica suena (0 = melancólica, 1 = alegre).",
        )
        tempo = st.number_input(
            "Ritmo (BPM)", 40, 250, 128,
            help="Pulsos por minuto: canciones lentas ~70, rápidas ~140.",
        )
        year = st.number_input("Año de lanzamiento", 1960, 2025, 2024)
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
    st.caption(f"Datos listos: **{st.session_state.get('origen_df', '')}** · {len(df):,} canción(es)")

# ===============================================================
# PREDICCIÓN
# ===============================================================

st.markdown("---")
st.header("2. Predecir intensidad")

if df is not None:
    if st.button("Predecir intensidad", width="stretch"):
        try:
            with st.spinner("Calculando la intensidad de tu canción..."):
                pred, avisos = predecir(df, modelo, prep)
            for aviso in avisos:
                st.warning(aviso)

            df = df.copy()
            df["energy_predicted"] = pred
            df["nivel_energia"] = [interpretar_energia(p)[0] for p in pred]
            df["puntaje_10"] = (df["energy_predicted"] * 10).round(1)

            # --- Resultado principal, en lenguaje llano ---
            promedio = df["energy_predicted"].mean()
            etiqueta, _ = interpretar_energia(promedio)
            puntaje = promedio * 10

            st.success("✓ Predicción lista")
            if len(df) == 1:
                st.markdown(
                    f"### Esta canción suena **{etiqueta.lower()}**: "
                    f"**{puntaje:.1f}/10**"
                )
            else:
                st.markdown(
                    f"### En promedio, tus canciones suenan **{etiqueta.lower()}**: "
                    f"**{puntaje:.1f}/10**"
                )
            st.caption(
                "0 = muy suave · 5 = intensidad media · 10 = muy intensa. "
                "Es una estimación del modelo, no una medición acústica."
            )

            st.markdown("#### Detalle por canción")
            columnas_a_mostrar = [
                c for c in ["track_name", "artist_name", "energy", "puntaje_10", "nivel_energia"]
                if c in df.columns
            ]
            st.dataframe(df[columnas_a_mostrar], width="stretch")
            if "energy" in df.columns:
                st.caption(
                    "`energy` es el valor real del dataset y `puntaje_10` lo "
                    f"estima el modelo; la diferencia promedio de este lote es de "
                    f"{(df['energy'] - df['energy_predicted']).abs().mean() * 10:.1f} puntos."
                )
            else:
                st.caption(
                    "`puntaje_10` va de 0 a 10 y `nivel_energia` traduce ese "
                    "valor a una categoría legible."
                )

            # =========================================================
            # VISUALIZACIONES ANALÍTICAS
            # =========================================================
            st.markdown("---")
            st.header("3. Visualizaciones Analíticas")

            st.markdown(
                "Tres vistas complementarias de las predicciones de este lote: "
                "cómo se **distribuyen**, cómo se comparan **entre géneros** y cómo "
                "evolucionan **en el tiempo**."
            )

            # --- Histograma ---
            st.markdown("#### Distribución de energía predicha")
            st.markdown(
                "Cuenta cuántas canciones caen en cada rango de energía (0 a 1). "
                "Sirve para ver si tu lote es mayormente intenso o mayormente suave."
            )
            fig_hist = px.histogram(
                df, x="energy_predicted", nbins=30,
                title="Distribución de Energía Predicha",
                color_discrete_sequence=["#1DB954"],
            )
            st.plotly_chart(estilo_grafico(fig_hist, TEMA_OSCURO), width="stretch")
            st.caption(
                "Cómo leerlo: cada barra es un tramo de 1/30 de la escala; cuanto "
                "más alta, más canciones tienen esa energía. Picos a la derecha = "
                "lote intenso; a la izquierda = lote relajado."
            )

            # --- Energía por género ---
            if "main_genre" in df.columns:
                st.markdown("#### Promedio de energía por género")
                st.markdown(
                    "Agrupa las predicciones por `main_genre` y promedia: permite "
                    "comparar qué géneros de tu dataset suena más intenso según el modelo."
                )
                df_gen = df.copy()
                if pd.api.types.is_numeric_dtype(df_gen["main_genre"]):
                    inverso = dict(enumerate(generos))
                    df_gen["main_genre"] = df_gen["main_genre"].map(
                        lambda x: inverso.get(x, x)
                    )
                fig_gen = px.bar(
                    df_gen.groupby("main_genre")["energy_predicted"].mean().reset_index(),
                    x="main_genre", y="energy_predicted",
                    color="energy_predicted", color_continuous_scale=ESCALA_VERDE,
                    title="Promedio de Energía por Género",
                )
                st.plotly_chart(estilo_grafico(fig_gen, TEMA_OSCURO), width="stretch")
                st.caption(
                    "Cómo leerlo: la altura de cada barra es la energía media de ese "
                    "género y el tono de verde refuerza el valor (más oscuro = más "
                    "energía). Géneros sin canciones no aparecen."
                )

            # --- Tendencia temporal ---
            if "release_year" in df.columns:
                st.markdown("#### Tendencia temporal de energía")
                st.markdown(
                    "Promedia las predicciones por `release_year` para ver cómo cambió "
                    "la intensidad de las canciones a lo largo de los años en tu lote."
                )
                fig_line = px.line(
                    df.groupby("release_year")["energy_predicted"].mean().reset_index(),
                    x="release_year", y="energy_predicted",
                    title="Tendencia Temporal de Energía Musical",
                    markers=True,
                )
                fig_line.update_traces(line_color="#1DB954", line_width=3)
                st.plotly_chart(estilo_grafico(fig_line, TEMA_OSCURO), width="stretch")
                st.caption(
                    "Cómo leerlo: cada punto es el promedio de un año; subidas = años "
                    "más intensos, bajadas = años más suaves. Saltos bruscos suelen "
                    "ser años con pocas canciones en el lote."
                )

            # =========================================================
            # INTERPRETACIÓN AUTOMÁTICA — HALLAZGO DESTACADO
            # =========================================================
            st.markdown("---")
            st.header("4. Qué significa el resultado")
            st.markdown(
                "Qué concluye el modelo sobre el lote que acabas de predecir."
            )

            promedio = float(df["energy_predicted"].mean())
            etiqueta, _ = interpretar_energia(promedio)
            puntaje = promedio * 10

            # Distribución de niveles en este lote (todas las categorías)
            orden_niveles = ["Muy Baja", "Baja", "Media", "Alta", "Muy Alta"]
            conteo = (
                df["nivel_energia"]
                .value_counts()
                .reindex(orden_niveles, fill_value=0)
                .astype(int)
            )
            total_pred = max(int(len(df)), 1)
            partes = [
                f"{'<strong>' + nivel + '</strong>' if nivel == etiqueta else nivel} "
                f"{conteo[nivel]} ({conteo[nivel] / total_pred * 100:.0f}%)"
                for nivel in orden_niveles
            ]
            posicion = min(max(promedio * 100.0, 0.0), 100.0)

            st.markdown(
                f"""
                <div class="p-hallazgo">
                  <div class="p-hallazgo-eyebrow">Hallazgo destacado de este lote</div>
                  <div class="p-hallazgo-valor">
                    Intensidad promedio: {etiqueta}
                    <span class="p-hallazgo-num">{puntaje:.1f}/10</span>
                    <span class="p-hallazgo-rango">en la escala 0–10</span>
                  </div>
                  <div class="p-scale">
                    <div class="p-scale-track"></div>
                    <div class="p-scale-marker" style="left:{posicion:.1f}%"></div>
                  </div>
                  <div class="p-scale-ticks">
                    <span>0 · Muy Baja</span><span>2</span><span>4</span>
                    <span>6</span><span>8</span><span>10 · Muy Alta</span>
                  </div>
                  <div class="p-hallazgo-conteo">
                    Nivel por canción: {" · ".join(partes)}
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if promedio > 0.7:
                st.success("Tus canciones son mayormente intensas y enérgicas.")
            elif promedio < 0.4:
                st.info("Tus canciones tienden a ser más suaves y relajadas.")
            else:
                st.warning("Tus canciones están balanceadas: hay de todo.")

            st.caption(
                "Estas son estimaciones del modelo a partir de 6 características "
                "musicales; sirven para comparar y explorar, no para afirmaciones "
                "formales. Umbrales de la escala: 0–2 Muy Baja · 2–4 Baja · "
                "4–6 Media · 6–8 Alta · 8–10 Muy Alta."
            )

        except Exception as e:
            st.error(f"No se pudo generar la predicción: {e}")
else:
    st.info("👆 Sube un archivo CSV, carga el dataset de ejemplo o ingresa una canción manualmente para comenzar.")

# ===============================================================
# DETALLES TÉCNICOS (al final, para quien quiera profundizar)
# ===============================================================

st.markdown("---")
with st.expander("🔬 Detalles técnicos del modelo (opcional)"):
    st.markdown(
        """
        - **Modelo:** XGBoost entrenado con 6 características: `danceability`,
          `loudness`, `valence`, `tempo`, `release_year` y `main_genre`.
        - **Preprocesamiento:** relleno de nulos → codificación del género →
          escalado, exactamente igual que en el entrenamiento.
        - **Salida:** energía estimada de 0 a 1, mostrada como puntaje de 0 a 10.
        """
    )
    if metricas and "XGBoost" in metricas:
        xgb = metricas["XGBoost"]
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("R²", f"{xgb['R²']:.3f}", help="Proporción de la varianza real que explica el modelo (0–1). Más cerca de 1 = mejor ajuste.")
        col2.metric("MAE", f"{xgb['MAE']:.3f}", help="Error medio absoluto en la escala 0–1.")
        col3.metric("RMSE", f"{xgb['RMSE']:.3f}", help="Raíz del error cuadrático medio; penaliza más los errores grandes.")
        col4.metric("CV Std", f"±{xgb['R²_CV_std']:.4f}", help="Variación del R² en validación cruzada: cuanto menor, más estable.")
        st.caption(
            f"XGBoost fue el mejor modelo del último entrenamiento "
            f"(R² = {xgb['R²']:.3f}, MAE = {xgb['MAE']:.3f})."
        )
        with st.expander("Comparación con los otros modelos"):
            filas = []
            for nombre, m in metricas.items():
                filas.append(
                    {
                        "Modelo": ("✅ " if nombre == "XGBoost" else "") + nombre,
                        "R²": round(m["R²"], 3),
                        "MAE": round(m["MAE"], 3),
                        "RMSE": round(m["RMSE"], 3),
                        "CV Std": f"±{m['R²_CV_std']:.4f}",
                    }
                )
            st.dataframe(pd.DataFrame(filas).sort_values("R²", ascending=False), hide_index=True, width="stretch")
            for nombre, desc in DESCRIPCION_MODELOS.items():
                if nombre in metricas:
                    st.markdown(f"- **{nombre}:** {desc}")
    else:
        st.caption("Métricas no disponibles: `reports/resultados_modelos.json` no encontrado.")

# ===============================================================
# FOOTER
# ===============================================================

st.markdown("---")
st.markdown(
    """
    <div style='text-align:center;color:#8a94a6;font-size:0.85rem;padding:1rem 0 2.5rem;'>
        🎧 Predicción de intensidad musical ·
        <a href="https://github.com/JCAM2327/The_Spotify_Project_models">Código en GitHub</a>
    </div>
    """,
    unsafe_allow_html=True,
)
