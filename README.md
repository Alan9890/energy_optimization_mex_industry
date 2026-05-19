# SEPNet + MILP para pronostico y optimizacion energetica en Ciudad Juarez

Proyecto de prueba de concepto para analizar precios marginales locales (PML) del Mercado Electrico Mayorista y usarlos en una estrategia de programacion de produccion energy-aware para una planta maquiladora virtual.

El flujo combina:

- Limpieza y consolidacion de datos historicos de CENACE para el nodo `01JUA-85`.
- Descomposicion VMD de la serie de precios.
- Modelo SEPNet basado en VMD + 1D-CNN + GRU para pronostico de precios.
- Optimizacion MILP con PySCIPOpt para reducir costo operativo energetico manteniendo una meta diaria de produccion.

## Objetivo

Demostrar una arquitectura analitica donde el pronostico de precios electricos se conecta con decisiones operativas de manufactura. El caso simula una planta con dos maquinas, inventario intermedio y una cuota logistica diaria de 1,400 unidades.

## Estructura del proyecto

```text
.
|-- DESCRIPTIVAS.py                     # Exploracion inicial de nodos y salud de datos
|-- Unificar.py                         # Consolida archivos CENACE y filtra el nodo 01JUA-85
|-- vmd_decomposition.py                # Genera IMFs con Variational Mode Decomposition
|-- training_SEPNet.py                  # Entrena modelos CNN-GRU por IMF y evalua pronostico
|-- optimizador_MILP.py                 # Simula optimizacion de produccion energy-aware
|-- Dataset_Juarez_Limpio.csv           # Dataset consolidado generado por Unificar.py
|-- Features_VMD_Juarez.csv             # IMFs generados por vmd_decomposition.py
|-- VMD_Descomposicion_Juarez.png       # Visualizacion de la descomposicion VMD
|-- SEPNet_Validacion_Juarez.png        # Validacion visual del pronostico SEPNet
|-- MILP_Resultados_Juarez.png          # Resultado visual de la optimizacion MILP
|-- requirements.txt                    # Dependencias de Python
`-- README.md
```

## Datos

Los archivos de entrada son CSV historicos de precios marginales locales de CENACE. En este repositorio se trabaja con archivos mensuales de 2021 y se filtra el nodo:

```text
01JUA-85
```

Variables usadas:

- `precio_marginal_local_pMWh`
- `componente_congestion_pMWh`
- `fecha`
- `hora`
- `clave_nodo`

El script `Unificar.py` genera `Dataset_Juarez_Limpio.csv`, ordenado cronologicamente y con indice temporal.

### Nota sobre archivos grandes

Los CSV originales pesan aproximadamente entre 38 MB y 46 MB cada uno. GitHub permite archivos menores a 100 MB, pero el repositorio completo puede volverse pesado. Para una publicacion mas limpia se recomienda una de estas opciones:

- Subir solo `Dataset_Juarez_Limpio.csv` y documentar como descargar los datos crudos desde CENACE.
- Usar Git LFS para versionar los CSV originales.
- Publicar una muestra pequena de datos y conservar los archivos completos fuera del repositorio.

## Instalacion

Se recomienda usar un entorno virtual.

```bash
python -m venv .venv
```

En Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

En macOS/Linux:

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

> Nota: `tensorflow` y `pyscipopt` pueden requerir dependencias del sistema segun el sistema operativo. Si `pyscipopt` falla al instalar, revisa la compatibilidad con SCIP para tu plataforma.

## Ejecucion del pipeline

Ejecuta los scripts en este orden:

### 1. Exploracion descriptiva

```bash
python DESCRIPTIVAS.py
```

Este script ayuda a identificar nodos relacionados con Ciudad Juarez y revisa valores nulos, estadisticas descriptivas y posibles spikes.

### 2. Consolidacion de datos

```bash
python Unificar.py
```

Salida esperada:

```text
Dataset_Juarez_Limpio.csv
```

### 3. Descomposicion VMD

```bash
python vmd_decomposition.py
```

Salidas esperadas:

```text
Features_VMD_Juarez.csv
VMD_Descomposicion_Juarez.png
```

El script usa las primeras 1000 horas del dataset limpio y genera 10 funciones de modo intrinseco (IMFs).

### 4. Entrenamiento SEPNet

```bash
python training_SEPNet.py
```

Salida esperada:

```text
SEPNet_Validacion_Juarez.png
```

Configuracion principal:

- `look_back = 24`: usa 24 horas pasadas para predecir la siguiente.
- `n_imfs = 10`: entrena una red por cada IMF.
- `train_size = 800`: usa 800 observaciones para entrenamiento.

La grafica de validacion muestra 176 puntos de prueba. El eje X representa las horas dentro del horizonte de prueba, de 0 a 175.

### 5. Optimizacion MILP

```bash
python optimizador_MILP.py
```

Salida esperada:

```text
MILP_Resultados_Juarez.png
```

El optimizador compara:

- Escenario base: operacion fija de 06:00 a 20:00.
- Escenario optimizado: encendido/apagado de maquinas para minimizar costo energetico.

## Metodologia

### VMD

La serie PML se descompone en 10 IMFs para separar patrones con distintas frecuencias. Estas senales se usan como caracteristicas de entrada para el modelo neuronal.

### SEPNet

Cada IMF entrena una red hibrida:

- Capas `Conv1D` para extraer patrones locales.
- Capas `MaxPooling1D` para reducir dimensionalidad temporal.
- Capa `GRU` para capturar dependencia secuencial.
- Capas densas para generar el pronostico de cada componente.

Las predicciones de las IMFs se suman para reconstruir el pronostico del precio PML.

### MILP

El modelo de optimizacion usa variables binarias para representar el estado operativo de dos maquinas:

- `Y1[t]`: maquina de ensamblaje pesado.
- `Y2[t]`: maquina de empaque final.

Tambien considera:

- Inventario en proceso (`WIP`).
- Inventario final.
- Capacidad maxima de buffer.
- Meta diaria de produccion.

La funcion objetivo minimiza el costo total de energia:

```text
sum_t precio[t] * (P1_MW * Y1[t] + P2_MW * Y2[t])
```

## Resultados generados

El repositorio produce tres visualizaciones principales:

- `VMD_Descomposicion_Juarez.png`: senal original e IMFs.
- `SEPNet_Validacion_Juarez.png`: comparacion entre PML real y pronostico.
- `MILP_Resultados_Juarez.png`: precio pronosticado vs operacion base y optimizada.

## Reproducibilidad

Para reproducir el experimento desde cero:

1. Coloca los CSV originales de CENACE en la carpeta raiz del proyecto.
2. Activa el entorno virtual.
3. Instala dependencias con `pip install -r requirements.txt`.
4. Ejecuta los scripts en el orden descrito.

Los scripts estan configurados para trabajar desde la carpeta raiz del proyecto.

## Subida a GitHub

Checklist sugerido antes del primer commit:

```bash
git init
git add README.md requirements.txt .gitignore *.py *.png Dataset_Juarez_Limpio.csv Features_VMD_Juarez.csv
git commit -m "Documenta pipeline SEPNet MILP"
git branch -M main
git remote add origin <URL_DEL_REPOSITORIO>
git push -u origin main
```

Si decides subir tambien los CSV crudos, revisa primero el tamano total del repositorio o usa Git LFS.

## Consideraciones

- El modelo SEPNet actual es una prueba de concepto y usa 15 epocas por IMF.
- La simulacion MILP usa una curva de precios de 24 horas definida dentro de `optimizador_MILP.py`.
- Para produccion, conviene separar parametros en archivos de configuracion y versionar datasets con DVC, Git LFS o almacenamiento externo.
- Los resultados pueden variar ligeramente por aleatoriedad del entrenamiento y optimizaciones numericas de TensorFlow.

## Posibles mejoras

- Agregar semillas reproducibles para NumPy y TensorFlow.
- Exportar metricas a CSV o JSON.
- Usar pronosticos SEPNet reales como entrada directa del MILP.
- Separar codigo en modulos reutilizables.
- Agregar pruebas unitarias para preprocesamiento y dimensiones de entrada.
- Parametrizar nodo, rango de fechas, numero de IMFs y horizonte de pronostico.

## Licencia

Licencia pendiente de definir por el autor del proyecto.
