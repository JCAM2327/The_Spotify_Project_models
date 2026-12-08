# 🎵 The Spotify Project - ML Specialist

## 🎯 Objetivos del Proyecto

### Preguntas de Negocio Principales

- ¿Qué variables musicales y contextuales explican mejor la intensidad musical de una canción?
- ¿Cómo varía la intensidad según género, década o artista?
- ¿Qué tan precisos pueden ser los modelos de predicción de intensidad?
- ¿Qué patrones emergen al analizar la importancia de variables en los modelos?
> ✅ Todas estas preguntas se abordan en los resultados generados por `ML_Specialist/src/main.py` y `reports/resultados_modelos.json`.  
> La importancia de variables se visualiza en `reports/figures/importancia_variables.png`.


### Preguntas Complementarias de Análisis

- ¿Qué características musicales tienen mayor impacto en la predicción de la intensidad?
- ¿Existen diferencias significativas en la intensidad musical entre géneros o décadas?
- ¿Se pueden identificar outliers o patrones inusuales en la intensidad musical?
- ¿Cómo varía la precisión del modelo al usar diferentes combinaciones de variables?
- ¿Qué canciones presentan mayor error de predicción y por qué?
> ✅ Estas preguntas se exploran con el pipeline (`ML_Specialist/src/main.py`) y los resultados en `reports/resultados_modelos.json`.

### Variables del Proyecto

**Variable Objetivo:**
- `energy` (nivel de intensidad/energía de la canción, 0-1)

**Variables de Entrada Sugeridas (Features):**
- `main_genre` o `genre`
- `tempo`
- `loudness`
- `danceability`
- `valence`
- `acousticness`
- `release_year` o `year`
- Columnas de calidad: `is_complete`, `is_valid_date`, `is_outlier`, `data_quality_score`

> ⚠️ Nota: Se eliminó `intensity_weighted` del conjunto de features para evitar **data leakage (fuga de datos)**.

---

## 📁 Estructura del Proyecto

```
The_Spotify_Project_models/
│
├── .streamlit/
│   └── config.toml                  # 🎨 Tema visual (verde Spotify, fondo, tipografía)
│
├── ML_Specialist/                   # Código del subproyecto
│   ├── app.py                       # 🖥️ Aplicación Streamlit (predicción)
│   ├── requirements.txt             # Dependencias del proyecto
│   ├── .gitignore
│   └── src/
│       ├── __init__.py
│       ├── main.py                  # 🚀 Pipeline de entrenamiento
│       ├── carga_dataset.py         # Descarga y validación del dataset (gdown)
│       ├── preprocesamiento.py      # Limpieza, codificación y selección de features
│       ├── modelado.py              # Entrenamiento y evaluación de modelos
│       ├── interpretacion.py        # Visualización e interpretación
│       └── utils.py                 # Funciones auxiliares (guardar resultados)
│
├── data/                            # Generado localmente (no versionado)
│   └── processed/
│       └── spotify_music_intensity_clean.csv   # Descargado por carga_dataset.py
│
├── models/                          # Generado por main.py
│   ├── preprocess.pkl               # ✅ Versionado: transformadores para la app
│   ├── xgboost.pkl                  # ✅ Versionado: modelo usado por la app
│   ├── regression_lineal.pkl        # (no versionado)
│   └── random_forest.pkl            # (no versionado)
│
├── reports/                         # Resultados versionados
│   ├── figures/
│   │   └── importancia_variables.png
│   └── resultados_modelos.json
│
├── README.md
└── LICENSE
```

`data/` (292 MB) se genera localmente con `carga_dataset.py` y está excluido del repositorio. De `models/` solo se versionan `xgboost.pkl` y `preprocess.pkl`, que son los que necesita la app web; `reports/resultados_modelos.json` alimenta las métricas que muestra la app.

## 🤖 Modelos de Machine Learning Implementados

Como la variable objetivo `energy` es **numérica continua**, este es un **problema de regresión supervisada**.

### 1. Regresión Lineal (Baseline) 📐

**Descripción:** Modelo estadístico que establece una relación lineal entre variables.

**Ventajas:**
- ✅ Simple, rápida, interpretable
- ✅ Fácil de entender los coeficientes
- ✅ Excelente punto de referencia (baseline)

**Desventajas:**
- ❌ No captura relaciones no lineales
- ❌ Sensible a outliers

**Cuándo usarla:** Como primer modelo para establecer una referencia inicial de rendimiento.

---

### 2. Random Forest Regressor 🌳

**Descripción:** Ensemble de múltiples árboles de decisión que combinan sus predicciones.

**Ventajas:**
- ✅ Maneja no linealidad automáticamente
- ✅ Robusto a outliers
- ✅ Proporciona importancia de variables
- ✅ No requiere normalización de datos

**Desventajas:**
- ❌ Menos interpretable que regresión lineal
- ❌ Requiere más recursos computacionales

**Cuándo usarlo:** Primer modelo robusto para obtener métricas comparables y entender qué variables importan.

---

### 3. XGBoost (Extreme Gradient Boosting) 🚀

**Descripción:** Algoritmo de boosting optimizado que construye árboles secuencialmente.

**Ventajas:**
- ✅ Máxima precisión en la mayoría de casos
- ✅ Maneja automáticamente valores faltantes
- ✅ Regularización incorporada (evita overfitting)
- ✅ Ampliamente usado en competencias de ML

**Desventajas:**
- ❌ Requiere ajuste de hiperparámetros
- ❌ Más tiempo de entrenamiento
- ❌ Menos interpretable

**Cuándo usarlo:** Modelo final o principal cuando necesitas máxima precisión.

---


## 🛠️ Instalación y Configuración

### Requisitos del Sistema

- Python 3.8 o superior
- pip (gestor de paquetes)
- 4GB RAM mínimo (8GB recomendado)

### Librerías Esenciales

Todas las dependencias están declaradas en `ML_Specialist/requirements.txt` (pandas, numpy, scikit-learn, xgboost, matplotlib, seaborn, gdown, streamlit, plotly).

### Pasos de Instalación

#### 1. Clonar el repositorio

```bash
git clone https://github.com/JCAM2327/The_Spotify_Project_models.git
cd The_Spotify_Project_models
```

#### 2. Crear entorno virtual (recomendado)

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python3 -m venv venv
source venv/bin/activate
```

#### 3. Instalar dependencias

```bash
pip install -r "ML_Specialist/requirements.txt"
```

#### 4. Descargar el dataset

El dataset no está versionado por tamaño. Descárgalo desde Google Drive con:

```bash
python "ML_Specialist/src/carga_dataset.py"
```

Esto crea `data/processed/spotify_music_intensity_clean.csv` con las columnas esperadas:
`track_id`, `track_name`, `artist_name`, `energy`, `loudness`, `danceability`, `valence`, `tempo`, `release_year`, `main_genre`, entre otras.

---

## 🚀 Uso del Proyecto

Ejecuta todos los comandos desde la **raíz del repositorio**.

### 1. Pipeline de entrenamiento

```bash
python "ML_Specialist/src/main.py"
```

**El pipeline ejecuta automáticamente:**
1. ✅ Carga y valida los datos desde `data/processed/`
2. ✅ Preprocesa (maneja nulos, codifica géneros)
3. ✅ Entrena 3 modelos (Regresión Lineal, Random Forest, XGBoost)
4. ✅ Evalúa con métricas (MAE, RMSE, R²) y validación cruzada de 5 folds
5. ✅ Genera el gráfico de importancia de variables
6. ✅ Guarda los modelos en `models/` y los resultados en `reports/resultados_modelos.json`
7. ✅ Muestra resumen en terminal con el mejor modelo

### 2. Aplicación web (Streamlit)

Hay una **demo publicada** en [Streamlit Community Cloud](https://thespotifyprojectmodels-hjop9gh3tgeqz9qgudbloi.streamlit.app); la primera carga puede tardar unos segundos porque la nube gratuita duerme la app sin visitas. Para ejecutarla en local:

```bash
streamlit run "ML_Specialist/app.py"
```

Requiere haber entrenado antes (genera `models/xgboost.pkl` y `models/preprocess.pkl`). La app está pensada también para visitantes no técnicos:

- abre con un **ejemplo precargado** y el resultado en lenguaje llano (no solo números);
- los campos están en **español** con ayuda contextual;
- las métricas y el detalle técnico quedan al final, como sección opcional.

La app aplica exactamente el mismo preprocesamiento del entrenamiento (relleno, codificación de géneros y escalado), permite subir un CSV o editar las canciones a mano, y ofrece predicciones con visualizaciones. La estética (verde Spotify `#1DB954`, fondo `#f5f7fa`, tarjetas de métricas y gráficos con paleta de marca) se define en `.streamlit/config.toml` más un bloque CSS dentro de `app.py`.

#### Nota técnica: prevención del crash `removeChild`

La app inyecta `lang="es"`, `translate="no"` y `<meta name="google" content="notranslate">` en el documento de Streamlit. Sin esto, la traducción automática de Chrome/Edge (activada porque Streamlit declara `lang="en"`) muta el DOM que React gestiona y la pantalla se rompe con:

```
NotFoundError: Failed to execute 'removeChild' on 'Node'
```

Es un problema conocido de React ([facebook/react#11538](https://github.com/facebook/react/issues/11538)), no del modelo ni del pipeline. Si el error persiste en tu navegador, prueba en modo incógnito con extensiones desactivadas.

---

### Convenciones de Nombres

- **Scripts:** `snake_case.py` (ej: `carga_dataset.py`)
- **Funciones:** `snake_case()` (ej: `entrenar_modelos()`)
- **Clases:** `PascalCase` (ej: `ModeloPredictor`)
- **Constantes:** `UPPER_CASE` (ej: `RANDOM_STATE = 42`)

## 📚 Recursos Adicionales

### Documentación Oficial

- [Scikit-learn](https://scikit-learn.org/stable/)
- [XGBoost](https://xgboost.readthedocs.io/)
- [Pandas](https://pandas.pydata.org/docs/)
- [Matplotlib](https://matplotlib.org/stable/index.html)


## 📄 Licencia

Este proyecto está bajo la Licencia MIT - ver el archivo [LICENSE](LICENSE) para más detalles.

---

