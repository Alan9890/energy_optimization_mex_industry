import pandas as pd
import glob

# 1. Encontrar todos los archivos CSV en la carpeta actual
# (Asegúrate de ejecutar esto en la carpeta donde tienes los 6 archivos de CENACE)
archivos_csv = glob.glob('*.csv')
print(f"Archivos encontrados: {archivos_csv}")

lista_df = []

for archivo in archivos_csv:
    try:
        df_temp = pd.read_csv(archivo)
    except UnicodeDecodeError:
        df_temp = pd.read_csv(archivo, encoding='latin1')
    
    # 2. Filtrar directamente el nodo de Juárez que ya identificamos
    df_jua = df_temp[df_temp['clave_nodo'] == '01JUA-85'].copy()
    lista_df.append(df_jua)

# 3. Concatenar toda la data en un solo DataFrame
df_completo = pd.concat(lista_df, ignore_index=True)

# 4. Preprocesamiento Temporal (Combinar fecha y hora)
df_completo['hora_str'] = (df_completo['hora'] - 1).astype(str).str.zfill(2)
df_completo['Datetime'] = pd.to_datetime(df_completo['fecha'] + ' ' + df_completo['hora_str'] + ':00:00')

# 5. Aislar variables, ordenar cronológicamente y eliminar duplicados (por si acaso)
df_ml = df_completo[['Datetime', 'precio_marginal_local_pMWh', 'componente_congestion_pMWh']].sort_values('Datetime')
df_ml.drop_duplicates(subset=['Datetime'], inplace=True)
df_ml.set_index('Datetime', inplace=True)

# 6. Guardar el dataset limpio y consolidado
nombre_salida = 'Dataset_Juarez_Limpio.csv'
df_ml.to_csv(nombre_salida)

print(f"\n--- DATASET CONSOLIDADO CREADO EXITOSAMENTE ---")
print(f"Archivo guardado como: {nombre_salida}")
print(f"Total de horas registradas: {len(df_ml)}")
print("\n--- ESTADÍSTICAS FINALES ---")
print(df_ml.describe())