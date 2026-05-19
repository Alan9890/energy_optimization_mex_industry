import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, GRU, Dense
from sklearn.metrics import mean_squared_error, mean_absolute_error
import os

# Desactivar warnings de TensorFlow para una consola limpia
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2' 

print("--- INICIANDO ENTRENAMIENTO SEPNET (VMD + CNN + GRU) ---")

# 1. Cargar Datos
df_imfs = pd.read_csv('Features_VMD_Juarez.csv')
df_real = pd.read_csv('Dataset_Juarez_Limpio.csv')

# Usaremos las 1000 horas que procesamos en el paso VMD
imf_data = df_imfs.values
real_price = df_real['precio_marginal_local_pMWh'].values[:len(imf_data)]

# 2. Hiperparámetros según la literatura
look_back = 24       # Usar 24 horas pasadas para predecir la siguiente hora
n_imfs = 10          # Número de modos VMD
train_size = 800     # 800 horas para entrenamiento, resto para prueba

predicciones_totales = np.zeros(len(imf_data) - look_back - train_size)
valores_reales = real_price[train_size + look_back:]

# 3. Bucle iterativo: Entrenar una red CNN-GRU por cada IMF
for i in range(n_imfs):
    print(f"Entrenando Red Neuronal para la señal IMF {i+1}/{n_imfs}...")
    
    # Escalar datos entre 0 y 1 (Requisito para redes neuronales)
    scaler = MinMaxScaler(feature_range=(0, 1))
    imf_scaled = scaler.fit_transform(imf_data[:, i].reshape(-1, 1))
    
    # Crear secuencias de tiempo (Ventana deslizante de 24h)
    X, y = [], []
    for t in range(len(imf_scaled) - look_back):
        X.append(imf_scaled[t:(t + look_back), 0])
        y.append(imf_scaled[t + look_back, 0])
    X, y = np.array(X), np.array(y)
    
    # Reshape para formato Keras [samples, time steps, features]
    if X.ndim != 2:
        raise ValueError(f"X debe tener 2 dimensiones antes del reshape, pero tiene forma {X.shape}")
    X = np.reshape(X, (X.shape[0], X.shape[1], 1))
    
    # Separar en Entrenamiento y Prueba
    X_train, X_test = X[:train_size], X[train_size:]
    y_train, y_test = y[:train_size], y[train_size:]
    
    # 4. Construir Arquitectura Híbrida (1D-CNN + GRU)
    model = Sequential()
    # Bloque CNN para extracción de características
    model.add(Conv1D(filters=32, kernel_size=2, activation='selu', padding='same', input_shape=(look_back, 1)))
    model.add(MaxPooling1D(pool_size=2))
    model.add(Conv1D(filters=64, kernel_size=4, activation='selu', padding='same'))
    model.add(MaxPooling1D(pool_size=2))
    model.add(Conv1D(filters=64, kernel_size=6, activation='selu', padding='same'))
    model.add(MaxPooling1D(pool_size=2))
    
    # Bloque GRU para memoria temporal
    model.add(GRU(24, activation='tanh'))
    model.add(Dense(24, activation='relu'))
    model.add(Dense(1)) # Salida final
    
    model.compile(optimizer='adam', loss='mse')
    
    # Mostrar la arquitectura de la red en la consola (solo la primera vez)
    if i == 0:
        print("\n--- Arquitectura de la Red Neuronal (Híbrida CNN-GRU) ---")
        model.summary()
        print("----------------------------------------------------------\n")
    
    # Entrenar modelo (15 epochs para la Prueba de Concepto)
    model.fit(X_train, y_train, epochs=15, batch_size=32, verbose=0)
    
    # Predecir sobre datos de prueba no vistos
    pred_scaled = model.predict(X_test, verbose=0)
    pred_real = scaler.inverse_transform(pred_scaled)
    
    # Acumular la predicción
    predicciones_totales += pred_real.flatten()

# 5. Evaluación de Resultados
rmse = np.sqrt(mean_squared_error(valores_reales, predicciones_totales))
mae = mean_absolute_error(valores_reales, predicciones_totales)

print("\n==========================================")
print("     RESULTADOS FINALES MODELO SEPNET     ")
print("==========================================")
print(f"RMSE (Raíz del Error Cuadrático Medio): ${rmse:.2f} MXN/MWh")
print(f"MAE (Error Absoluto Medio):             ${mae:.2f} MXN/MWh")
print("==========================================")

# 6. Gráfica de Validación
plt.figure(figsize=(12, 6))
plt.plot(valores_reales, label='PML Real (Mercado Juárez)', color='red', linewidth=2)
plt.plot(predicciones_totales, label='Pronóstico IA (SEPNet)', color='blue', linestyle='dashed', linewidth=2)
plt.title('Validación del Pronóstico de Energía en Ciudad Juárez (Horizonte de Prueba)')
plt.xlabel('Tiempo (Horas)')
plt.ylabel('Precio Eléctrico ($/MWh)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('SEPNet_Validacion_Juarez.png', dpi=300)
print("\nGráfica de validación guardada como 'SEPNet_Validacion_Juarez.png'")
plt.show()
