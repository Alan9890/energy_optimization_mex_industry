import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from vmdpy import VMD

print("--- INICIANDO DESCOMPOSICIÓN VMD ---")

# 1. Cargar el dataset limpio
df = pd.read_csv('Dataset_Juarez_Limpio.csv', parse_dates=['Datetime'], index_col='Datetime')

# Extraer la señal (el arreglo de precios PML)
# Para la prueba rápida, tomaremos una muestra representativa (ej. las primeras 1000 horas)
# para que tu computadora no se congele renderizando, luego lo aplicaremos a todo.
f = df['precio_marginal_local_pMWh'].values[:1000] 

# 2. Configurar los hiperparámetros de VMD basados en la literatura (SEPNet)
alpha = 2000       # Penalización de ancho de banda (data-fidelity)
tau = 0.           # Tolerancia al ruido
K = 10             # Número de Funciones de Modo Intrínseco (IMFs) según la literatura
DC = 0             # Sin componente de corriente continua impuesta
init = 1           # Inicialización uniforme de las frecuencias centrales (omegas)
tol = 1e-7         # Tolerancia de convergencia

# 3. Ejecutar el algoritmo VMD
print(f"Procesando {len(f)} horas con K={K} modos...")
u, u_hat, omega = VMD(f, alpha, tau, K, DC, init, tol)

# 4. Graficar los resultados para validación visual
plt.figure(figsize=(12, 15))

# Graficar la señal original
plt.subplot(K + 1, 1, 1)
plt.plot(f, color='red')
plt.title('Señal Original: PML Nodo Ciudad Juárez (Primeras 1000 hrs)')
plt.ylabel('$/MWh')

# Graficar cada uno de los 10 IMFs extraídos
colores = ['blue', 'green', 'orange', 'purple', 'brown', 'pink', 'gray', 'olive', 'cyan', 'magenta']
for i in range(K):
    plt.subplot(K + 1, 1, i + 2)
    plt.plot(u[i, :], color=colores[i])
    plt.ylabel(f'IMF {i+1}')

plt.xlabel('Tiempo (Horas)')
plt.tight_layout()
plt.savefig('VMD_Descomposicion_Juarez.png', dpi=300)
print("Descomposición completada. Gráfica guardada como 'VMD_Descomposicion_Juarez.png'")
plt.show()

# 5. Guardar los IMFs procesados para la Red Neuronal
df_imfs = pd.DataFrame(u.T, columns=[f'IMF_{i+1}' for i in range(K)])
df_imfs.to_csv('Features_VMD_Juarez.csv', index=False)
print("Características guardadas en 'Features_VMD_Juarez.csv'. ¡Listas para la 1D-CNN!")