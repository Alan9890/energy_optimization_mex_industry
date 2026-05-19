import pandas as pd

# 1. Cargar el dataset (ajusta el nombre si es necesario)
nombre_archivo = '05_PreciosMargLocales_SIN_MDA_Mes_Mar01_v2021.csv'
try:
    df = pd.read_csv(nombre_archivo)
except UnicodeDecodeError:
    df = pd.read_csv(nombre_archivo, encoding='latin1')

# 2. Buscar nodos que correspondan a Ciudad Juárez
# Usamos 'JUA' como filtro heurístico común en las claves del CENACE
nodos_juarez = df[df['clave_nodo'].str.contains('JUA', na=False, case=False)]['clave_nodo'].unique()

if len(nodos_juarez) > 0:
    print(f"Nodos encontrados para Juárez: {nodos_juarez}")
    
    # Tomaremos el primer nodo de la lista para nuestro modelo (ej. Zona de Carga principal)
    nodo_objetivo = nodos_juarez[0]
    print(f"\nFiltrando serie de tiempo para el nodo: {nodo_objetivo}")
    df_juarez = df[df['clave_nodo'] == nodo_objetivo].copy()

    # 3. Preprocesamiento Temporal: Combinar fecha y hora en formato DateTime
    # CENACE marca las horas de 1 a 24. Python (datetime) requiere de 0 a 23.
    df_juarez['hora_str'] = (df_juarez['hora'] - 1).astype(str).str.zfill(2)
    df_juarez['Datetime'] = pd.to_datetime(df_juarez['fecha'] + ' ' + df_juarez['hora_str'] + ':00:00')
    
    # 4. Aislar variables para el modelo Deep Learning y ordenar cronológicamente
    df_ml = df_juarez[['Datetime', 'precio_marginal_local_pMWh', 'componente_congestion_pMWh']].sort_values('Datetime')
    df_ml.set_index('Datetime', inplace=True)

    # 5. Análisis de salud de los datos (Missing-values y Outliers)
    print("\n--- VALORES NULOS (MISSING VALUES) ---")
    print(df_ml.isnull().sum())
    
    print("\n--- ESTADÍSTICAS DESCRIPTIVAS (Detección de Spikes) ---")
    print(df_ml.describe())

else:
    print("No se encontraron nodos con la etiqueta 'JUA'. Mostrando los primeros 50 nodos únicos para búsqueda manual:")
    print(df['clave_nodo'].unique()[:50])