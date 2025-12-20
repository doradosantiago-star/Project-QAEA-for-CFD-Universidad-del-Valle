import pennylane as qml
from pennylane import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import fsolve
import time

# ==========================================
# 1. MOTOR DE FÍSICA (Exacta)
# ==========================================
gamma = 1.4
x_shock = 2.1

def get_area(x):
    return 1.0 + 2.2 * (x - 1.5)**2

def solve_exact_flow(x_arr):
    def area_mach(M, ratio):
        if M <= 0: return 1e5
        face = (2/(gamma+1)) * (1 + (gamma-1)/2 * M**2)
        return (1/M**2) * (face)**((gamma+1)/(gamma-1)) - ratio**2
    
    def shock_jump(M1):
        term = 1 + 0.5*(gamma-1)*M1**2
        denom = gamma*M1**2 - 0.5*(gamma-1)
        rho_r = ((gamma+1)*M1**2)/(2+(gamma-1)*M1**2)
        p_r = 1 + (2*gamma/(gamma+1))*(M1**2 - 1)
        t_r = p_r / rho_r
        return np.sqrt(term/denom), rho_r**(gamma/(gamma-1)) * p_r**(-1/(gamma-1)), t_r

    M_out, R_out, T_out = [], [], []
    P0, T0, A_star = 1.0, 1.0, 1.0
    shock_done = False

    for x in x_arr:
        area = get_area(x)
        ratio = area / A_star
        if x < 1.5: 
            m = fsolve(area_mach, 0.1, args=(ratio))[0]
        elif x < x_shock: 
            m = fsolve(area_mach, 2.5, args=(ratio))[0]
        elif x >= x_shock and not shock_done:
            m_pre = fsolve(area_mach, 2.5, args=(ratio))[0]
            m_post, p0_l, t_ratio = shock_jump(m_pre)
            P0 *= p0_l
            A_star = 1.0 / p0_l
            shock_done = True
            m = m_post
        else: 
            m = fsolve(area_mach, 0.1, args=(area/A_star))[0]
        
        t_static = T0 / (1 + 0.5*(gamma-1)*m**2)
        rho_static = (P0 * (t_static/T0)**(gamma/(gamma-1))) / t_static
        M_out.append(m)
        R_out.append(rho_static)
        T_out.append(t_static)

    return np.array(M_out), np.array(R_out), np.array(T_out)

# ==========================================
# 2. CIRCUITO CUÁNTICO
# ==========================================
def run_qae_circuit(data_in, n_precision_qubits):
    n_total = n_precision_qubits + 1
    dev = qml.device("default.qubit", wires=n_total)
    max_val = np.max(data_in) * 1.0001
    norm_data = np.clip(data_in / max_val, 0, 1.0)
    results = []

    @qml.qnode(dev)
    def circuit(val_target):
        theta_val = 2 * np.arcsin(np.sqrt(val_target))
        for w in range(n_precision_qubits):
            qml.Hadamard(wires=w)
        target_wire = n_precision_qubits
        for i in range(n_precision_qubits):
            power_of_2 = 2**(n_precision_qubits - 1 - i)
            rotation_angle = theta_val * 2 * power_of_2
            qml.CRY(rotation_angle, wires=[i, target_wire])
        qml.adjoint(qml.QFT)(wires=range(n_precision_qubits))
        return qml.probs(wires=range(n_precision_qubits))

    for val in norm_data:
        probs = circuit(val)
        k_measured = np.argmax(probs)
        theta_estimated = (k_measured * np.pi) / (2**n_precision_qubits)
        val_estimated = np.sin(theta_estimated)**2
        results.append(val_estimated * max_val)
    return np.array(results)

# ==========================================
# 3. GENERACIÓN DE DATOS
# ==========================================
x_fine = np.linspace(0.0, 3.0, 100)
M_ex, R_ex, T_ex = solve_exact_flow(x_fine)

x_q = np.linspace(0.1, 2.9, 25) 
M_true_q, R_true_q, T_true_q = solve_exact_flow(x_q)

print("Calculando simulaciones (n=10 qubits)...")
M_q = run_qae_circuit(M_true_q, 10)
R_q = run_qae_circuit(R_true_q, 10)
T_q = run_qae_circuit(T_true_q, 10)

# ==========================================
# 4. GRÁFICA ESTILO VERTICAL (FILAS)
# ==========================================
plt.rcParams.update({'font.family': 'serif', 'font.size': 11})

# CAMBIO CLAVE: 3 filas, 1 columna. Tamaño vertical (10x15)
fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 15))

# --- GRÁFICA 1: DENSIDAD (Arriba) ---
ax1.plot(x_fine, R_ex, 'k-', linewidth=1.2, label='Exacto')
ax1.plot(x_q, R_q, 's', markerfacecolor='none', markeredgecolor='blue', label='Simulación')
ax1.set_title('Densidad de masa vs. Posición de la tobera', fontweight='bold')
# ax1.set_xlabel('Posición de la tobera x') # Opcional si quieres ahorrar espacio
ax1.set_ylabel(r'Densidad de masa $\rho$')
ax1.set_xlim(0, 3)
ax1.set_ylim(0.2, 1.02)
ax1.grid(True, linestyle=':', alpha=0.5)
ax1.legend()

# --- GRÁFICA 2: TEMPERATURA (Medio) ---
ax2.plot(x_fine, T_ex, 'k-', linewidth=1.2, label='Exacto')
ax2.plot(x_q, T_q, 's', markerfacecolor='none', markeredgecolor='green', label='Simulación')
ax2.set_title('Temperatura vs. Posición de la tobera', fontweight='bold')
# ax2.set_xlabel('Posición de la tobera x') 
ax2.set_ylabel(r'Temperatura $T$')
ax2.set_xlim(0, 3)
ax2.set_ylim(0.5, 1.02)
ax2.grid(True, linestyle=':', alpha=0.5)
ax2.legend()

# --- GRÁFICA 3: MACH (Abajo) ---
ax3.plot(x_fine, M_ex, 'k-', linewidth=1.2, label='Exacto')
ax3.plot(x_q, M_q, 's', markerfacecolor='none', markeredgecolor='red', label='Simulación')
ax3.set_title('Número de Mach vs. Posición de la tobera', fontweight='bold')
ax3.set_xlabel('Posición de la tobera x') # Solo ponemos la etiqueta X abajo del todo
ax3.set_ylabel(r'Número de Mach $M$')
ax3.set_xlim(0, 3)
ax3.set_ylim(0, 2.5)
ax3.grid(True, linestyle=':', alpha=0.5)
ax3.legend()

plt.tight_layout()
plt.show()

# ==========================================
# 3. ANÁLISIS DE ERROR
# ==========================================
# Usamos 30 puntos para que no tarde demasiado
x_test = np.linspace(0.1, 2.9, 30) 
M_true, R_true, T_true = solve_exact_flow(x_test)

# Lista de qubits (Máximo 12 si usas laptop estándar para que no tarde horas)
qubit_counts = [4, 6, 8, 10, 12]

errors_rho = []
errors_mach = []
errors_temp = []

print(f"{'Qubits':<8} | {'T(s)':<6} | {'Err Rho':<10} | {'Err Mach':<10} | {'Err Temp':<10}")
print("-" * 60)

for n in qubit_counts:
    start_t = time.time()
    
    R_est = run_qae_circuit(R_true, n)
    M_est = run_qae_circuit(M_true, n)
    T_est = run_qae_circuit(T_true, n) # <-- Nueva linea calculando temperatura
    
    # Calcular errores relativos (%)
    e_r = np.mean(np.abs(R_est - R_true) / (R_true + 1e-5)) * 100
    e_m = np.mean(np.abs(M_est - M_true) / (M_true + 1e-5)) * 100
    e_t = np.mean(np.abs(T_est - T_true) / (T_true + 1e-5)) * 100
    
    errors_rho.append(e_r)
    errors_mach.append(e_m)
    errors_temp.append(e_t)
    
    dt = time.time() - start_t
    print(f"{n:<8} | {dt:.1f}   | {e_r:.4f}%    | {e_m:.4f}%    | {e_t:.4f}%")

# ==========================================
# 4. GRÁFICA FINAL
# ==========================================
plt.rcParams.update({'font.family': 'serif', 'font.size': 12})
fig, ax = plt.subplots(figsize=(10, 6))

ax.semilogy(qubit_counts, errors_rho, 'o-', color='navy', label='Densidad')
ax.semilogy(qubit_counts, errors_mach, 's-', color='crimson', label='Mach')
ax.semilogy(qubit_counts, errors_temp, '^-', color='forestgreen', label='Temperatura') # <-- Nueva linea verde

# Línea teórica 1/2^n
ref = [errors_rho[0] * (1/2**(n-qubit_counts[0])) for n in qubit_counts]
ax.semilogy(qubit_counts, ref, 'k--', alpha=0.5, label=r'Teórico $O(1/2^n)$')

ax.set_title('Convergencia del algoritmo', fontsize=14, fontweight='bold')
ax.set_xlabel('Número de Qubits de precisión ($n$)')
ax.set_ylabel('Error relativo promedio (%)')
ax.grid(True, which="both", ls="--", alpha=0.4)
ax.legend()

plt.tight_layout()
plt.show()