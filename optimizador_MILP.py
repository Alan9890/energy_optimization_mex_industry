from pyscipopt import Model, quicksum
import matplotlib.pyplot as plt
import numpy as np

print("--- INICIANDO SIMULACIÓN MILP: MAQUILADORA ENERGY-AWARE ---")

# ==========================================
# 1. PARÁMETROS DEL SISTEMA (Virtual Plant)
# ==========================================
HORAS = 24
# Utilizamos una curva de precios simulada basada en la volatilidad de Juárez (SEPNet)
# Hay un "Spike" de congestión severo entre las 16:00 y las 20:00 hrs.
precios_sepnet = [450, 420, 400, 390, 410, 430, 480, 520, 600, 650, 
                  620, 600, 580, 610, 800, 1800, 2500, 2800, 2200, 1500, 
                  900, 700, 550, 480]

# Parámetros de Maquinaria y Logística
TARGET_OUTPUT = 1400       # Cuota logística transfronteriza (unidades/día)
MAX_BUFFER = 500           # Capacidad máxima del inventario intermedio

# Máquina 1: Ensamblaje Pesado (Alto consumo)
P1_MW = 2.5                # Consumo en MW
RATE_1 = 100               # Tasa de producción (unidades/hora)

# Máquina 2: Empaque Final (Bajo consumo)
P2_MW = 1.0                # Consumo en MW
RATE_2 = 100               # Tasa de producción (unidades/hora)

# ==========================================
# 2. ESCENARIO BASE: PRODUCCIÓN "CIEGA" AL PRECIO
# ==========================================
# La planta opera de 06:00 a 20:00 (14 horas = 1400 unidades)
costo_base = 0
estado_base_m1 = []
for t in range(HORAS):
    if 6 <= t < 20:
        costo_base += (P1_MW + P2_MW) * precios_sepnet[t]
        estado_base_m1.append(1)
    else:
        estado_base_m1.append(0)

# ==========================================
# 3. ESCENARIO OPTIMIZADO: MODELO MILP (PySCIPOpt)
# ==========================================
modelo = Model("Juarez_Energy_Aware_Scheduling")
modelo.hideOutput(True) # Ocultar logs matemáticos detallados

# Variables de Decisión
Y1 = {} # Estado binario Máquina 1 (1=On, 0=Off)
Y2 = {} # Estado binario Máquina 2 (1=On, 0=Off)
WIP = {} # Inventario en proceso (Buffer entre M1 y M2)
Final_Inv = {} # Inventario de producto terminado

for t in range(HORAS):
    Y1[t] = modelo.addVar(vtype="B", name=f"M1_{t}")
    Y2[t] = modelo.addVar(vtype="B", name=f"M2_{t}")
    WIP[t] = modelo.addVar(vtype="C", lb=0, ub=MAX_BUFFER, name=f"WIP_{t}")
    Final_Inv[t] = modelo.addVar(vtype="C", lb=0, name=f"Inv_{t}")

# Restricciones Dinámicas (Balance de Flujo Logístico)
for t in range(HORAS):
    if t == 0:
        modelo.addCons(WIP[t] == RATE_1 * Y1[t] - RATE_2 * Y2[t])
        modelo.addCons(Final_Inv[t] == RATE_2 * Y2[t])
    else:
        # El inventario actual es el anterior + lo que entra - lo que sale
        modelo.addCons(WIP[t] == WIP[t-1] + RATE_1 * Y1[t] - RATE_2 * Y2[t])
        modelo.addCons(Final_Inv[t] == Final_Inv[t-1] + RATE_2 * Y2[t])

# Restricción Terminal Transfronteriza (Target Output)
modelo.addCons(Final_Inv[HORAS-1] >= TARGET_OUTPUT)

# Función Objetivo: Minimizar Costo Total de Energía (OPEX)
costo_total = quicksum(precios_sepnet[t] * (P1_MW * Y1[t] + P2_MW * Y2[t]) for t in range(HORAS))
modelo.setObjective(costo_total, "minimize")

# Resolver el modelo
print("Optimizando itinerario de producción...")
modelo.optimize()

# ==========================================
# 4. EXTRACCIÓN DE RESULTADOS Y MÉTRICAS
# ==========================================
if modelo.getStatus() == "optimal":
    costo_optimo = modelo.getObjVal()
    ahorro_pct = ((costo_base - costo_optimo) / costo_base) * 100
    
    estado_opt_m1 = [modelo.getVal(Y1[t]) for t in range(HORAS)]
    estado_opt_m2 = [modelo.getVal(Y2[t]) for t in range(HORAS)]
    niveles_wip = [modelo.getVal(WIP[t]) for t in range(HORAS)]
    
    print("\n==========================================")
    print("     RESULTADOS FINALES DE OPERACIÓN      ")
    print("==========================================")
    print(f"Costo OPEX Escenario Base (Sin IA):  ${costo_base:,.2f} MXN")
    print(f"Costo OPEX Optimizado (Con SEPNet):  ${costo_optimo:,.2f} MXN")
    print(f"Ahorro Neto Logrado:                 ${(costo_base - costo_optimo):,.2f} MXN")
    print(f"Porcentaje de Reducción OPEX:        {ahorro_pct:.2f}%")
    print("Cumplimiento Logístico:              100% (1,400 unidades listas)")
    print("==========================================\n")
    
    # 5. GRÁFICA DE DEMOSTRACIÓN (Para el Paper CILOG)
    fig, ax1 = plt.subplots(figsize=(12, 6))

    # Graficar Precio de Energía
    color = 'tab:red'
    ax1.set_xlabel('Tiempo (Horas)')
    ax1.set_ylabel('Precio PML ($/MWh)', color=color)
    ax1.plot(range(HORAS), precios_sepnet, color=color, linewidth=2, marker='o', label='Precio Pronosticado (SEPNet)')
    ax1.tick_params(axis='y', labelcolor=color)
    ax1.grid(True)

    # Graficar Estado de Máquina Base vs Optimizado
    ax2 = ax1.twinx()
    color_base = 'tab:gray'
    color_opt = 'tab:blue'
    ax2.set_ylabel('Estado Operativo (1=On, 0=Off)')
    
    # Rellenar áreas bajo la curva para mostrar cuándo operan
    ax2.fill_between(range(HORAS), 0, estado_base_m1, alpha=0.3, color=color_base, label='Operación Base ("Ciega")')
    ax2.step(range(HORAS), estado_opt_m1, where='mid', color=color_opt, linewidth=3, label='Operación Optimizada MILP')

    # Ajustes finales de gráfica
    fig.tight_layout()
    plt.title('Sincronización de Producción vs Volatilidad de Precios (Búferes Virtuales)')
    fig.legend(loc="upper left", bbox_to_anchor=(0.1,0.9))
    plt.savefig('MILP_Resultados_Juarez.png', dpi=300)
    print("Gráfica guardada como 'MILP_Resultados_Juarez.png'.")
    plt.show()
else:
    print("El optimizador no encontró una solución factible. Revisa los parámetros.")