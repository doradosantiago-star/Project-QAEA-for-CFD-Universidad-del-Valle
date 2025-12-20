import pennylane as qml
from pennylane import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import fsolve
import time

#Valores dados 

gamma = 1.4
x_shock = 2.1

def get_area(x):
    return 1.0 + 2.2 * (x - 1.5)**2

def solve_exact_flow(x_arr):
    # Solución analítica 
    def area_mach(M, ratio):
        if M <= 0: return 1e5
        face = (2/(gamma+1)) * (1 + (gamma-1)/2 * M**2)
        return (1/M**2) * (face)**((gamma+1)/(gamma-1)) - ratio**2
    
    def shock_jump(M1):
        term = 1 + 0.5*(gamma-1)*M1**2
        denom = gamma*M1**2 - 0.5*(gamma-1)
        rho_r = ((gamma+1)*M1**2)/(2+(gamma-1)*M1**2)
        p_r = 1 + (2*gamma/(gamma+1))*(M1**2 - 1)
        # Temperatura Ratio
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
            m_post, p0_l, t0_ratio = shock_jump(m_pre) 
            P0 *= p0_l
            A_star = 1.0 / p0_l
            shock_done = True
            m = m_post
        else: 
            m = fsolve(area_mach, 0.1, args=(area/A_star))[0]
        
        # Cálculos termodinámicos
        t_static = T0 / (1 + 0.5*(gamma-1)*m**2)
        rho_static = (P0 * (t_static/T0)**(gamma/(gamma-1))) / t_static
        
        M_out.append(m)
        R_out.append(rho_static)
        T_out.append(t_static)

    return np.array(M_out), np.array(R_out), np.array(T_out)

# 2. SIMULACIÓN DE CIRCUITO 
def run_qae_circuit(data_in, n_precision_qubits):
    n_total = n_precision_qubits + 1
    dev = qml.device("default.qubit", wires=n_total)

    max_val = np.max(data_in) * 1.0001
    norm_data = np.clip(data_in / max_val, 0, 1.0)
    
    results = []

    @qml.qnode(dev)
    def circuit(val_target):
        theta_val = 2 * np.arcsin(np.sqrt(val_target))
        
        # 1. Hadamards en registro de conteo
        for w in range(n_precision_qubits):
            qml.Hadamard(wires=w)
            
        # 2. Operador de Grover Controlado 
        target_wire = n_precision_qubits
        
        for i in range(n_precision_qubits):

            power_of_2 = 2**(n_precision_qubits - 1 - i)
            
            rotation_angle = theta_val * 2 * power_of_2
            qml.CRY(rotation_angle, wires=[i, target_wire])
            
        # 3. QFT Inversa
        qml.adjoint(qml.QFT)(wires=range(n_precision_qubits))
        
        return qml.probs(wires=range(n_precision_qubits))

    # Ejecución
    for val in norm_data:
        probs = circuit(val)
        k_measured = np.argmax(probs)
        
        # Interpretación del entero k que se usa en Grover
        theta_estimated = (k_measured * np.pi) / (2**n_precision_qubits)
        val_estimated = np.sin(theta_estimated)**2
        results.append(val_estimated * max_val)
        
    return np.array(results)

# 3. ANÁLISIS DE ERROR
x_test = np.linspace(0.1, 2.9, 30) 
M_true, R_true, T_true = solve_exact_flow(x_test)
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
    T_est = run_qae_circuit(T_true, n) 
    
    e_r = np.mean(np.abs(R_est - R_true) / (R_true + 1e-5)) * 100
    e_m = np.mean(np.abs(M_est - M_true) / (M_true + 1e-5)) * 100
    e_t = np.mean(np.abs(T_est - T_true) / (T_true + 1e-5)) * 100
    
    errors_rho.append(e_r)
    errors_mach.append(e_m)
    errors_temp.append(e_t)
    
    dt = time.time() - start_t
    print(f"{n:<8} | {dt:.1f}   | {e_r:.4f}%    | {e_m:.4f}%    | {e_t:.4f}%")

# 4. GRÁFICA FINAL

plt.rcParams.update({'font.family': 'serif', 'font.size': 12})
fig, ax = plt.subplots(figsize=(10, 6))

ax.semilogy(qubit_counts, errors_rho, 'o-', color='navy', label='Densidad')
ax.semilogy(qubit_counts, errors_mach, 's-', color='crimson', label='Mach')
ax.semilogy(qubit_counts, errors_temp, '^-', color='forestgreen', label='Temperatura')

# Línea teórica 
ref = [errors_rho[0] * (1/2**(n-qubit_counts[0])) for n in qubit_counts]
ax.semilogy(qubit_counts, ref, 'k--', alpha=0.5, label=r'Teórico $O(1/2^n)$')

ax.set_title('Convergencia del algoritmo', fontsize=14, fontweight='bold')
ax.set_xlabel('Número de Qubits de precisión ($n$)')
ax.set_ylabel('Error relativo promedio (%)')
ax.grid(True, which="both", ls="--", alpha=0.4)
ax.legend()

plt.tight_layout()
plt.show()