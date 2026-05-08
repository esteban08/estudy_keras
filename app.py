import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import joblib

# Configuración de la página
st.set_page_config(page_title="Dashboard CRISP-ML", page_icon="📊", layout="wide")

# Inicializar variables de sesión para el quiz si no existen
if 'score' not in st.session_state:
    st.session_state.score = 0
if 'quiz_submitted' not in st.session_state:
    st.session_state.quiz_submitted = False

# Cargar el modelo y los datos de manera cacheada
@st.cache_resource
def load_model():
    try:
        model = joblib.load('modelo_regresion.pkl')
        features = joblib.load('features.pkl')
        return model, features
    except Exception:
        return None, None

@st.cache_data
def load_data():
    try:
        df = pd.read_csv('cleaned_data.csv')
        return df
    except Exception:
        return None

model, features = load_model()
df = load_data()

# ==========================================
# BARRA LATERAL (Sidebar Navigation)
# ==========================================
st.sidebar.title("Navegación")
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/3281/3281289.png", width=100)
page = st.sidebar.radio("Ir a:", ["🏠 Predicción del Modelo", "📊 Análisis Exploratorio (EDA)", "🧠 Quiz Interactivo"])

st.sidebar.divider()
st.sidebar.info("Proyecto desarrollado bajo la metodología CRISP-ML(Q).")

# ==========================================
# PÁGINA 1: Predicción
# ==========================================
if page == "🏠 Predicción del Modelo":
    st.title("🎓 Predictor de Deserción Escolar")
    st.markdown("""
    Esta aplicación utiliza un modelo de **Regresión Lineal** para predecir la tasa de deserción escolar (`DESERCIÓN`) basándose en métricas de cobertura y eficiencia.
    """)
    st.divider()

    if model is None:
        st.warning("⚠️ El modelo no ha sido encontrado. Por favor, asegúrate de correr el cuaderno `03_Modeling.ipynb` primero para generar `modelo_regresion.pkl`.")
    else:
        st.subheader("Ingresa los datos para la predicción:")
        
        input_data = {}
        # Usamos columnas para estructurar los inputs
        cols = st.columns(2)
        for i, feature in enumerate(features):
            with cols[i % 2]:
                input_data[feature] = st.number_input(f"{feature} (%)", min_value=0.0, max_value=250.0, value=50.0, step=1.0)
        
        if st.button("🔮 Predecir Deserción", use_container_width=True, type="primary"):
            input_df = pd.DataFrame([input_data])
            prediction = model.predict(input_df)[0]
            prediction = max(0, prediction) # Evitar predicciones negativas
            
            st.success(f"### Tasa de Deserción Predicha: {prediction:.2f}%")
            if prediction > 10:
                st.error("Alerta: La tasa predictiva sugiere un alto riesgo de deserción en esta configuración.")
            else:
                st.balloons()

# ==========================================
# PÁGINA 2: EDA (Análisis Exploratorio)
# ==========================================
elif page == "📊 Análisis Exploratorio (EDA)":
    st.title("📊 Análisis Exploratorio de Datos (EDA)")
    
    if df is None:
        st.error("⚠️ No se encontró el dataset `cleaned_data.csv`. Por favor ejecuta el cuaderno `01_ETL.ipynb` primero.")
    else:
        st.markdown("Explora las variables numéricas y categóricas del sistema educativo mediante las siguientes fichas interactivas.")
        
        # Fichas (Tabs) para separar las gráficas
        tab1, tab2, tab3, tab4 = st.tabs(["📈 Análisis Estadístico", "📊 Histogramas", "📦 Caja de Bigotes (Boxplots)", "📉 Gráficos de Barras"])
        
        num_cols = df.select_dtypes(include=['float64', 'int64']).columns.tolist()
        cat_cols = df.select_dtypes(include=['object']).columns.tolist()

        with tab1:
            st.subheader("Resumen Estadístico")
            st.dataframe(df.describe().T, use_container_width=True)
            
            st.subheader("Primeros 10 Registros")
            st.dataframe(df.head(10), use_container_width=True)
            
        with tab2:
            st.subheader("Histogramas de Variables Numéricas")
            selected_hist = st.selectbox("Selecciona una variable para el Histograma:", num_cols, index=num_cols.index('DESERCIÓN') if 'DESERCIÓN' in num_cols else 0)
            
            fig, ax = plt.subplots(figsize=(10, 5))
            sns.histplot(df[selected_hist], kde=True, color='skyblue', ax=ax)
            ax.set_title(f"Distribución de {selected_hist}")
            st.pyplot(fig)
            
        with tab3:
            st.subheader("Caja de Bigotes (Boxplots)")
            st.markdown("Útil para identificar valores atípicos (outliers).")
            selected_box = st.selectbox("Selecciona una variable numérica:", num_cols, key='box')
            
            fig, ax = plt.subplots(figsize=(10, 3))
            sns.boxplot(x=df[selected_box], color='lightgreen', ax=ax)
            ax.set_title(f"Boxplot de {selected_box}")
            st.pyplot(fig)
            
        with tab4:
            st.subheader("Gráficos de Barras (Top 15 Departamentos)")
            if 'DEPARTAMENTO' in cat_cols and 'DESERCIÓN' in num_cols:
                # Agrupamos por departamento y sacamos la media de deserción
                grouped = df.groupby('DEPARTAMENTO')['DESERCIÓN'].mean().sort_values(ascending=False).head(15)
                
                fig, ax = plt.subplots(figsize=(12, 6))
                sns.barplot(x=grouped.values, y=grouped.index, palette='viridis', ax=ax)
                ax.set_title("Top 15 Departamentos con Mayor Tasa de Deserción Promedio")
                ax.set_xlabel("Deserción Promedio (%)")
                st.pyplot(fig)
            else:
                st.warning("No se encontraron las variables necesarias ('DEPARTAMENTO' y 'DESERCIÓN') para este gráfico.")

# ==========================================
# PÁGINA 3: Quiz Interactivo
# ==========================================
elif page == "🧠 Quiz Interactivo":
    st.title("🧠 Demuestra tus conocimientos")
    st.markdown("Responde este breve quiz sobre metodologías de Machine Learning y Análisis de Datos.")
    
    st.write("---")
    
    q1 = st.radio("1. ¿Qué significan las siglas EDA?", 
                  ("Exploratory Data Automation", "Exploratory Data Analysis", "Electronic Data Assessment", "Extra Data Analytics"))
    
    q2 = st.radio("2. ¿En qué etapa de CRISP-ML se eliminan los valores nulos y se transforman los datos?", 
                  ("Modelado", "Despliegue", "Preparación de Datos (ETL)", "Evaluación"))
    
    q3 = st.radio("3. Si queremos predecir una variable continua como el porcentaje de deserción, ¿Qué modelo es más adecuado?", 
                  ("Regresión Logística", "Clasificación por Árboles", "Regresión Lineal", "K-Means"))
    
    q4 = st.radio("4. ¿Para qué sirve un gráfico de Caja de Bigotes (Boxplot)?",
                  ("Para identificar valores atípicos (outliers) y ver la distribución", "Para ver el cambio a lo largo del tiempo (series temporales)", "Solo para variables categóricas", "Para predecir el futuro"))

    if st.button("Enviar Respuestas", type="primary"):
        score = 0
        if q1 == "Exploratory Data Analysis": score += 1
        if q2 == "Preparación de Datos (ETL)": score += 1
        if q3 == "Regresión Lineal": score += 1
        if q4 == "Para identificar valores atípicos (outliers) y ver la distribución": score += 1
        
        st.session_state.score = score
        st.session_state.quiz_submitted = True
        
    if st.session_state.quiz_submitted:
        st.divider()
        st.subheader(f"Obtuviste {st.session_state.score} de 4 puntos.")
        
        if st.session_state.score == 4:
            st.success("¡Excelente! Eres un experto en Data Science. 🏆")
            st.balloons()
        elif st.session_state.score >= 2:
            st.info("¡Buen trabajo! Tienes bases sólidas. 👍")
        else:
            st.warning("Te recomendamos revisar los cuadernos de Jupyter para repasar los conceptos. 📚")
