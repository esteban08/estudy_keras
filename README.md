# 🎓 Predictor de Deserción Escolar (CRISP-ML)

![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat&logo=Streamlit&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-%23F7931E.svg?style=flat&logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/pandas-%23150458.svg?style=flat&logo=pandas&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-%23F37626.svg?style=flat&logo=Jupyter&logoColor=white)

Este proyecto implementa el ciclo de vida completo de un modelo de Machine Learning utilizando la metodología **CRISP-ML** (Cross-Industry Standard Process for Machine Learning con Quality Assurance). 

El objetivo principal es predecir la tasa de **Deserción Escolar** (`DESERCIÓN`) basándonos en variables del sistema educativo como la cobertura y las tasas de aprobación/reprobación.

## 📁 Estructura del Proyecto

1. **`01_ETL.ipynb`**: Extracción, Transformación y Carga. *Asegúrate de ejecutar este cuaderno primero para generar el archivo `cleaned_data.csv` a partir del dataset original `EDUCACION.csv`.*
2. **`02_EDA.ipynb`**: Análisis Exploratorio de Datos. Visualizaciones y matrices de correlación.
3. **`03_Modeling.ipynb`**: Ingeniería del modelo. Se entrena una **Regresión Lineal** y se exporta el modelo listo para producción (`modelo_regresion.pkl`).
4. **`app.py`**: Aplicación web desarrollada en Streamlit para el despliegue interactivo del modelo.
5. **`index.html` & `style.css`**: Landing page explicativa del proyecto.
6. **`requirements.txt`**: Dependencias necesarias para ejecutar el código.

## 🚀 Instalación y Ejecución

### 1. Preparar el Entorno
Te recomendamos usar un entorno virtual. Para instalar las dependencias compatibles para Streamlit:

```bash
pip install -r requirements.txt
```

### 2. Ejecutar la Pipeline de Datos (Generar el CSV limpio)
Abre tu entorno de Jupyter Notebook y ejecuta los cuadernos en orden secuencial:

1. Ejecuta **`01_ETL.ipynb`**. Esto procesará `EDUCACION.csv` (o tu dataset base) y guardará el dataset transformado como **`cleaned_data.csv`**.
2. Opcionalmente, ejecuta **`02_EDA.ipynb`** para ver los gráficos.
3. Ejecuta **`03_Modeling.ipynb`** para entrenar el modelo. Esto generará `modelo_regresion.pkl` y `features.pkl`.

### 3. Ejecutar la App de Streamlit
Una vez generado el modelo, lanza la aplicación:

```bash
streamlit run app.py
```

### 4. Ver la Landing Page
Simplemente abre el archivo `index.html` en cualquier navegador web para explorar la descripción del problema, el objetivo y el diccionario de datos.

## 🧠 Metodología CRISP-ML(Q)
El proyecto ha sido estructurado en base a las siguientes etapas:
- **1 y 2. Entendimiento del Negocio y Datos**: Definido en el HTML y cuadernos.
- **3. Preparación de Datos**: Cuaderno ETL.
- **4 y 5. Modelado y Evaluación**: Cuadernos EDA y Modeling.
- **6. Despliegue**: Streamlit (`app.py`).
- **7. Mantenimiento**: Código modular con librerías versionadas en `requirements.txt`.
