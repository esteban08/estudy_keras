import nbformat as nbf
import os

# Create 01_ETL.ipynb
nb_etl = nbf.v4.new_notebook()
nb_etl.cells = [
    nbf.v4.new_markdown_cell("# Etapa 1 y 2: Identificación del Problema y Recolección de Datos\n\n**Problema:** Predecir la tasa de deserción escolar (`DESERCIÓN`) basándonos en variables de cobertura, matrícula y otras métricas del sistema educativo.\n\n**Datos:** Archivo `EDUCACION.csv` (En lugar de `tested.csv`, ya que es el disponible en el entorno)."),
    nbf.v4.new_markdown_cell("# Etapa 3: Preparación de Datos (ETL)\n\nEn este cuaderno realizaremos el proceso de **Extracción, Transformación y Carga (ETL)**."),
    nbf.v4.new_markdown_cell("### Paso 1: Importar librerías necesarias"),
    nbf.v4.new_code_cell("import pandas as pd\nimport numpy as np\nimport os\n\n# Configuramos pandas para ver todas las columnas\npd.set_option('display.max_columns', None)"),
    nbf.v4.new_markdown_cell("### Paso 2: Carga de los Datos\nVamos a cargar el dataset original."),
    nbf.v4.new_code_cell("file_path = 'EDUCACION.csv'\n\ntry:\n    df = pd.read_csv(file_path, encoding='utf-8')\nexcept Exception as e:\n    print(f'Error al leer el archivo: {e}')\n\nprint(f'Dimensiones del dataset: {df.shape}')\ndf.head()"),
    nbf.v4.new_markdown_cell("### Paso 3: Transformación de los Datos\nLimpieza de valores nulos, conversión de tipos de datos (las columnas con porcentajes `%` deben ser numéricas)."),
    nbf.v4.new_code_cell("# Convertir columnas con formato de porcentaje a numérico (float)\ndef clean_percentage(val):\n    if isinstance(val, str):\n        return float(val.replace('%', '').replace(',', '.'))\n    return val\n\n# Seleccionar columnas que tienen porcentajes para transformarlas\nfor col in df.columns:\n    if df[col].dtype == object and df[col].str.contains('%').any():\n        df[col] = df[col].apply(clean_percentage)\n\n# Llenar valores nulos (NaN) con 0 o con la media dependiendo del caso\n# Para simplicidad rellenaremos los numéricos con la mediana y categóricos con moda\nfor col in df.select_dtypes(include=['float64', 'int64']).columns:\n    df[col].fillna(df[col].median(), inplace=True)\n\nfor col in df.select_dtypes(include=['object']).columns:\n    df[col].fillna(df[col].mode()[0], inplace=True)\n\nprint('Datos después de la transformación:')\ndf.head()"),
    nbf.v4.new_markdown_cell("### Paso 4: Exportar la base de datos limpia\nGuardaremos la data preparada en un nuevo archivo CSV para ser usado en las siguientes etapas."),
    nbf.v4.new_code_cell("cleaned_path = 'cleaned_data.csv'\ndf.to_csv(cleaned_path, index=False, encoding='utf-8')\nprint(f'Datos limpios guardados en: {cleaned_path}')")
]
nbf.write(nb_etl, '01_ETL.ipynb')

# Create 02_EDA.ipynb
nb_eda = nbf.v4.new_notebook()
nb_eda.cells = [
    nbf.v4.new_markdown_cell("# Etapa 4: Análisis Exploratorio de Datos (EDA)\n\nEn este cuaderno exploraremos los datos limpios para encontrar patrones y correlaciones."),
    nbf.v4.new_markdown_cell("### Paso 1: Importar librerías"),
    nbf.v4.new_code_cell("import pandas as pd\nimport matplotlib.pyplot as plt\nimport seaborn as sns\n\nsns.set_theme(style='whitegrid')"),
    nbf.v4.new_markdown_cell("### Paso 2: Cargar datos limpios"),
    nbf.v4.new_code_cell("df = pd.read_csv('cleaned_data.csv')\ndf.head()"),
    nbf.v4.new_markdown_cell("### Paso 3: Análisis Descriptivo e Información de Variables"),
    nbf.v4.new_code_cell("print(df.info())\nprint('\\nEstadísticas descriptivas:')\ndf.describe()"),
    nbf.v4.new_markdown_cell("### Paso 4: Visualización de Datos\nVeamos la distribución de nuestra variable objetivo: `DESERCIÓN`."),
    nbf.v4.new_code_cell("plt.figure(figsize=(10, 6))\nsns.histplot(df['DESERCIÓN'], bins=30, kde=True, color='blue')\nplt.title('Distribución de la Tasa de Deserción Escolar')\nplt.xlabel('Deserción (%)')\nplt.ylabel('Frecuencia')\nplt.show()"),
    nbf.v4.new_markdown_cell("### Paso 5: Matriz de Correlación\nIdentificamos las variables más correlacionadas con la deserción."),
    nbf.v4.new_code_cell("plt.figure(figsize=(15, 10))\n# Seleccionamos solo las variables numéricas\nnum_cols = df.select_dtypes(include=['float64', 'int64']).columns\ncorr = df[num_cols].corr()\nsns.heatmap(corr[['DESERCIÓN']].sort_values(by='DESERCIÓN', ascending=False), annot=True, cmap='coolwarm')\nplt.title('Correlación de variables con DESERCIÓN')\nplt.show()")
]
nbf.write(nb_eda, '02_EDA.ipynb')

# Create 03_Modeling.ipynb
nb_mod = nbf.v4.new_notebook()
nb_mod.cells = [
    nbf.v4.new_markdown_cell("# Etapa 5: Ingeniería de Modelos y Evaluación\n\nAplicaremos un modelo de **Regresión Lineal**, ya que nuestra variable objetivo (`DESERCIÓN`) es continua (porcentaje de deserción)."),
    nbf.v4.new_markdown_cell("### Paso 1: Importar librerías de Machine Learning"),
    nbf.v4.new_code_cell("import pandas as pd\nimport numpy as np\nfrom sklearn.model_selection import train_test_split\nfrom sklearn.linear_model import LinearRegression\nfrom sklearn.metrics import mean_squared_error, r2_score\nimport joblib"),
    nbf.v4.new_markdown_cell("### Paso 2: Cargar y Preparar los Datos para el Modelo"),
    nbf.v4.new_code_cell("df = pd.read_csv('cleaned_data.csv')\n\n# Seleccionamos variables predictoras (X) y la variable objetivo (y)\n# Por simplicidad, tomaremos algunas variables clave numéricas de cobertura y tamaño de grupo\nfeatures = ['COBERTURA_NETA', 'COBERTURA_BRUTA', 'APROBACIÓN', 'REPROBACIÓN', 'TAMAÑO_PROMEDIO_DE_GRUPO']\n\n# Verificamos si TAMAÑO_PROMEDIO_DE_GRUPO existe y es numérico, sino la ignoramos\nfeatures = [f for f in features if f in df.columns]\n\nX = df[features]\ny = df['DESERCIÓN']\n\nprint(f'Variables predictoras: {features}')"),
    nbf.v4.new_markdown_cell("### Paso 3: División en Train y Test\nSeparamos los datos en 80% para entrenamiento y 20% para pruebas."),
    nbf.v4.new_code_cell("X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)\nprint(f'Tamaño de entrenamiento: {X_train.shape}')\nprint(f'Tamaño de prueba: {X_test.shape}')"),
    nbf.v4.new_markdown_cell("### Paso 4: Entrenamiento del Modelo (Regresión Lineal)"),
    nbf.v4.new_code_cell("model = LinearRegression()\nmodel.fit(X_train, y_train)\nprint('Modelo entrenado con éxito.')"),
    nbf.v4.new_markdown_cell("### Paso 5: Evaluación del Modelo"),
    nbf.v4.new_code_cell("y_pred = model.predict(X_test)\n\nmse = mean_squared_error(y_test, y_pred)\nrmse = np.sqrt(mse)\nr2 = r2_score(y_test, y_pred)\n\nprint(f'Root Mean Squared Error (RMSE): {rmse:.2f}')\nprint(f'R^2 Score: {r2:.2f}')"),
    nbf.v4.new_markdown_cell("### Paso 6: Despliegue - Guardar el modelo\nExportamos el modelo entrenado usando `joblib` para poder integrarlo en la aplicación de Streamlit."),
    nbf.v4.new_code_cell("joblib.dump(model, 'modelo_regresion.pkl')\nprint('Modelo guardado como modelo_regresion.pkl')")
]
nbf.write(nb_mod, '03_Modeling.ipynb')

print("Notebooks creados con éxito.")
