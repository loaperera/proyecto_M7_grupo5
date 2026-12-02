## M7 Grupo 5
# Análisis de Trayectoria Balística con resistencia aerodinámica
# Apartado 1. Calibración de la plataforma de lanzamiento
import numpy as np
import matplotlib.pyplot as plt

### Datos de partida
M_calib = np.array([
    [1.05,  0.02, -0.01],
    [0.01,  0.98,  0.03],
    [-0.02, 0.01,  1.02]
])
V_medido = np.array([15.2, 4.5, 98.1])

### Desarrollo matemático con numpy
def resolver_acelerometro(M, v):
    """
    Resuelve el sistema lineal M * a = v utilizando numpy.linalg.solve
    para desacoplar el acelerómetro triaxial de la plataforma de lanzamiento.
    """
    a_real = np.linalg.solve(M, v)
    
    # Impresión con interpretación física en consola
    print("--- APARTADO 1: CALIBRACIÓN DEL ACELERÓMETRO TRIACIAL ---")
    print(f"Vector de aceleración real a = {a_real} m/s^2")
    print("Interpretación física: El vector de aceleración corregido elimina el acoplamiento "
          "cruzado de los sensores debido a tolerancias de fabricación, permitiendo obtener "
          "el valor real de la aceleración experimentada por la sonda[cite: 3].\n")
    
    return a_real

### Visualización en matplotlib
def mostrar_grafica_apartado1():
    a_res = resolver_acelerometro(M_calib, V_medido)
    fig, ax = plt.subplots(figsize=(8, 6))

#Gráfica de barras para las componentes del vector de aceleración
    ejes = ['Eje X (ax)', 'Eje Y (ay)', 'Eje Z (az)']
    colores = ['#2b5c8f', '#d95f02', '#7570b3']
    barras = ax.bar(ejes, a_res, color=colores, width=0.5)
    ax.set_title('Apartado 1: Calibración y Desacoplamiento del Acelerómetro 3D', fontsize=12, fontweight='bold')
    ax.set_ylabel('Aceleración real [m/s2]', fontsize=10)
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    
#Añadir valores numéricos encima de cada barra
    for barra in barras:
        altura = barra.get_height()
        ax.annotate(f'{altura:.2f} m/s2',
                    xy=(barra.get_x() + barra.get_width() / 2, altura),
                    xytext=(0, 5),  # Desplazamiento vertical en puntos
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=9, fontweight='bold')

#Cuadro de texto con el reporte numérico oficial (Requisito de GUI)
    texto_res = (f"Resultados Numéricos:\n"
                 f"• ax = {a_res[0]:.4f} m/s2\n"
                 f"• ay = {a_res[1]:.4f} m/s2\n"
                 f"• az = {a_res[2]:.4f} m/s2")
    ax.text(0.03, 0.82, texto_res, transform=ax.transAxes, fontsize=10,
            bbox=dict(boxstyle='round,pad=0.5', facecolor='white', edgecolor='#cccccc', alpha=0.9))
    plt.tight_layout()
    plt.show()
    
if __name__=="__main__":
    mostrar_grafica_apartado1()

### Desarrollo matemático manual
import numpy as np

def mi_linalg_solve(A, b):
    # Convertir a matrices flotantes para evitar divisiones enteras
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)
    n = len(b)
    # 1. Crear la matriz aumentada [A | b] para operar juntas
    Ab = np.column_stack((A, b))
    # 2. Eliminación hacia adelante (hacer ceros por debajo de la diagonal principal)
    for i in range(n):
        # Pivoteo parcial: buscar el mayor valor absoluto en la columna i (desde la fila i)
        max_row = i + np.argmax(np.abs(Ab[i:, i]))
        # Intercambiar la fila actual con la fila del pivote máximo
        if max_row != i:
            Ab[[i, max_row]] = Ab[[max_row, i]] 
        # Comprobación de matriz singular (evitar división por cero)
        if np.abs(Ab[i, i]) < 1e-12:
            raise ValueError("La matriz es singular o tiene determinante cero; el sistema no tiene solución única.")
        # Anular los elementos debajo del pivote en la columna i
        for j in range(i + 1, n):
            factor = Ab[j, i] / Ab[i, i]
            Ab[j, i:] -= factor * Ab[i, i:]
    # 3. Sustitución hacia atrás (despejar las incógnitas x de abajo hacia arriba)
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        # x[i] = (término independiente - suma de los productos conocidos) / coeficiente diagonal
        suma = np.dot(Ab[i, i+1:n], x[i+1:n])
        x[i] = (Ab[i, -1] - suma) / Ab[i, i]
    return x

### Desarrollo matemático con factorización LU
import numpy as np
from scipy.linalg import lu_factor, lu_solve

def resolver_acelerometro_lu(M, v):
    """
    Resuelve el sistema lineal M * a = v utilizando Factorización LU 
    (scipy.linalg.lu_factor y lu_solve) para desacoplar el acelerómetro triaxial.
    """
    # 1. Realizar la descomposición LU de la matriz de calibración con pivoteo
    # Devuelve una tupla con los factores compactos y la información de los pivotes
    lu, piv = lu_factor(M)
    # 2. Resolver el sistema lineal utilizando la descomposición previa
    a_real = lu_solve((lu, piv), v)
    # Impresión con interpretación física en consola
    print("--- APARTADO 1: CALIBRACIÓN DEL ACELERÓMETRO (FACTORIZACIÓN LU) ---")
    print(f"Vector de aceleración real a = {a_real} m/s^2")
    print("Interpretación física: La factorización LU descompone la matriz de acoplamiento "
          "en matrices triangulares, optimizando el cálculo numérico para eliminar las "
          "interferencias cruzadas de los sensores y obtener con precisión la aceleración real[cite: 3].\n")
    return a_real

if __name__ == "__main__":
    a_inicial = resolver_acelerometro_lu(M_calib, V_medido)

def Test_LU_factorization(): 
  A = array(
        [
          [1, 2],
          [3, 4],
       ]
       )
  b = array([1, 1]) 
  LU, piv = lu_factor(A)
  print("LU=", LU)
  print("pivot=", piv)
  x = lu_solve((LU, piv), b)
  print("x =", x, matmul(A,x)-b )

### Desarrollo matemático con jacobi
 def Jacobi(A,b): 
    N = len(b)
    x, D, R = zeros(N), zeros(N), zeros((N,N))
    xn = 1 + x 
    tolerance = 1e-10
    k, max_iter = 0, 100
    for i in range(N): 
     for  j in range(N): 
       if i==j: 
          D[i] = A[i,j]
          R[i,j] = 0 
       else:
          R[i,j] = A[i,j]
    while norm(xn - x) > tolerance  and  k < max_iter: 
        x = xn
        xn = (b - dot(R, x)) / D
    return x 

### Desarrollo matemático con Gauss Seidel

def Gauss_Seidel(A, b):
    N = len(b)
    x1, x2, b1 = zeros(N), zeros(N), zeros(N)
    Error, tolerance = 1, 1e-10 
    k, max_iter = 0, 100
    while Error > tolerance  and  k < max_iter: 
        x1[:] = x2[:]   # x1=x2 does not work 
        for i in range(N):
            b1[i] = b[i] - dot( A[i, i+1:], x1[i+1:] )  # old values  
        for i in range(N):
            x2[i]  = ( b1[i] - dot( A[i, :i], x2[:i] ) )/ A[i, i] 
        Error = norm(x2-x1)
        k += 1
    return x2     

# Apartado 2. Caracterización Aerodinámica 
from numpy import array, polyfit, polyval, linspace, diag, transpose, matmul
from numpy.linalg import svd, solve  
import matplotlib.pyplot as plt

### Método para ajuste lineal por numpy
def Test_numpy_regression():
    q_tunel = array([500, 1000, 1500, 2000, 2500, 3000])
    F_drag_tunel = array([12.1, 25.3, 37.8, 51.0, 62.5, 76.2])
    c = polyfit(q_tunel, F_drag_tunel, deg=1)
    CDA = c[0]
    print("Drag coefficient CDA:", CDA)

    xp = linspace(0, 3000, 100)
    yp = CDA * xp
    plt.scatter(q_tunel, F_drag_tunel, label='Data')
    plt.plot(xp, yp, 'r', label='Linear regression')
    plt.legend()
    plt.show()

if __name__ == "__main__":
    Test_numpy_regression()

### Método para ajuste lineal manual
def Vandermonde(x, N, M):
    return array([[x[j]**i for i in range(1, N+1)] for j in range(M)])

def regression_vandermonde(x, y, N):
    M = len(x)
    A = Vandermonde(x, N, M)
    return solve(matmul(transpose(A), A), matmul(transpose(A), y))

def polynomial(w, x):
    N = len(w)
    return sum(w[k] * x**(k+1) for k in range(N))


def Test_manual_regression():
    q_tunel = array([500, 1000, 1500, 2000, 2500, 3000])
    F_drag_tunel = array([12.1, 25.3, 37.8, 51.0, 62.5, 76.2])
    w = regression_vandermonde(q_tunel, F_drag_tunel, 1)
    CDA = w[0]
    print("Drag coefficient CDA:", CDA)
    xp = array([500, 1000, 1500, 2000, 2500, 3000])
    yp = polynomial(w, xp)
    plt.scatter(q_tunel, F_drag_tunel, label='Data')
    plt.plot(xp, yp, 'r', label='Linear regression')
    plt.legend()
    plt.show()

if __name__ == "__main__":
    Test_manual_regression()

# Apartado 3. Modelo Atmosférico Local
# Apartado 3. Modelo Atmosférico Local
import numpy as np
import matplotlib.pyplot as plt


# ==============================================================================
# 1. FUNCIONES MATEMÁTICAS (maths)
# ==============================================================================

def my_vandermonde(x, y, xp):
    """
    Interpolación mediante matriz de Vandermonde: A * {c} = {y}
    I_q(x) = c_0 + c_1*x + ... + c_q*x^q
    """
    n = len(x)

    # Construimos la matriz de Vandermonde con potencias crecientes
    A = np.vander(x, N=n, increasing=True)

    # Resolvemos el sistema A * {c} = {y}
    coeficientes = np.linalg.solve(A, y)

    # Evaluamos el polinomio en xp
    resultado = np.polynomial.polynomial.polyval(xp, coeficientes)

    return resultado


def my_lagrange(x, y, xp):
    """
    Interpolación de Lagrange desarrollada:
    I_q(x) = sum_{j=0}^{q} y_j * l_j(x)
    """
    n = len(x)
    resultado = 0.0

    for j in range(n):
        # Construimos el polinomio base de Lagrange l_j(xp)
        L = 1.0
        for i in range(n):
            if i != j:
                L = L * (xp - x[i]) / (x[j] - x[i])

        resultado += y[j] * L

    return resultado


def numpy_lagrange(x, y, xp):
    """
    Interpolación polinómica utilizando NumPy puro (polyfit + polyval).
    """
    # Polinomio interpolante de grado q = n - 1
    coeficientes = np.polyfit(x, y, len(x) - 1)

    # Evaluamos el polinomio en xp
    resultado = np.polyval(coeficientes, xp)

    return resultado


# ==============================================================================
# 2. MODELO ATMOSFÉRICO Y VALIDACIÓN (physics)
# ==============================================================================

def modelo_atmosferico():
    """
    Apartado 3. Modelo Atmosférico Local:
    Calcula la densidad en el apogeo (h = 405 m), valida el modelo
    y genera las curvas interpoladas con los tres métodos.
    """
    # Atmósfera Estándar ISA: Altitud (m) y densidad (kg/m^3)
    altitudes_isa = np.array([0.0, 500.0, 1000.0, 1500.0, 2000.0, 2500.0])
    densidades_isa = np.array([1.225, 1.167, 1.112, 1.058, 1.007, 0.957])

    # Altitud del apogeo
    h_apogeo = 405.0

    # Calculamos la densidad con los tres métodos
    rho_vandermonde = my_vandermonde(altitudes_isa, densidades_isa, h_apogeo)
    rho_lagrange = my_lagrange(altitudes_isa, densidades_isa, h_apogeo)
    rho_numpy = numpy_lagrange(altitudes_isa, densidades_isa, h_apogeo)

    print("DENSIDAD DEL AIRE EN EL APOGEO")
    print("-----------------------------------")
    print("Altitud:", h_apogeo, "m")
    print("My Vandermonde:", rho_vandermonde, "kg/m^3")
    print("My Lagrange:   ", rho_lagrange, "kg/m^3")
    print("NumPy:         ", rho_numpy, "kg/m^3")

    print("\nInterpretación física:")
    print("A 405 m de altitud la densidad del aire es ligeramente inferior")
    print("a la del nivel del mar (1.225 kg/m^3), lo que reduce la resistencia aerodinámica.")

    # Validación en un nodo conocido (h = 500 m -> rho = 1.167 kg/m^3)
    rho_test = my_lagrange(altitudes_isa, densidades_isa, 500.0)

    print("\nVALIDACION")
    print("-----------------------------------")
    print("Densidad conocida en h = 500 m: 1.167 kg/m^3")
    print("Error de interpolación:", abs(rho_test - 1.167))

    # Comparación entre métodos
    print("\nDIFERENCIA ENTRE METODOS")
    print("-----------------------------------")
    print("Vandermonde - Lagrange:", abs(rho_vandermonde - rho_lagrange))
    print("Vandermonde - NumPy:   ", abs(rho_vandermonde - rho_numpy))

    # Puntos para representar las curvas
    M = 100
    hm = np.linspace(0, 2500, M)

    rhom_vandermonde = np.zeros(M)
    rhom_lagrange = np.zeros(M)
    rhom_numpy = np.zeros(M)

    for i in range(M):
        rhom_vandermonde[i] = my_vandermonde(altitudes_isa, densidades_isa, hm[i])
        rhom_lagrange[i] = my_lagrange(altitudes_isa, densidades_isa, hm[i])
        rhom_numpy[i] = numpy_lagrange(altitudes_isa, densidades_isa, hm[i])

    return (altitudes_isa, densidades_isa, hm,
            rhom_vandermonde, rhom_lagrange, rhom_numpy,
            h_apogeo, rho_lagrange)


# ==============================================================================
# 3. REPRESENTACIÓN GRÁFICA (gui)
# ==============================================================================

def graficar_apartado3(altitudes_isa, densidades_isa, hm,
                       rhom_vandermonde, rhom_lagrange, rhom_numpy,
                       h_apogeo, rho_apogeo):
    """
    Representa los datos ISA, los tres polinomios interpolantes
    y la densidad calculada en el apogeo con estilos diferenciados.
    """
    plt.figure(figsize=(10, 6))

    # 1. Vandermonde: línea continua ancha y semitransparente de fondo (azul)
    plt.plot(hm, rhom_vandermonde, '-', linewidth=6.5, alpha=0.45, color='tab:blue',
             label='Interpolación Vandermonde (my_vandermonde)')

    # 2. Lagrange: línea discontinua más fina encima (naranja)
    plt.plot(hm, rhom_lagrange, '--', linewidth=2.2, color='tab:orange',
             label='Interpolación Lagrange (my_lagrange)')

    # 3. NumPy: triángulos espaciados encima para no tapar las líneas (verde)
    plt.plot(hm, rhom_numpy, '^', markersize=6, markevery=7, color='tab:green',
             label='Interpolación NumPy (polyfit)')

    # 4. Nodos ISA y punto de apogeo en primer plano
    plt.plot(altitudes_isa, densidades_isa, 'ko', markersize=7, zorder=5,
             label='Datos ISA')
    plt.plot(h_apogeo, rho_apogeo, 'rs', markersize=9, zorder=6,
             label=f'Apogeo (h = {h_apogeo} m)')

    plt.xlabel('Altitud h (m)')
    plt.ylabel('Densidad $\\rho$ (kg/m$^3$)')
    plt.title('Apartado 3. Modelo Atmosférico Local')

    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.show()


# ==============================================================================
# 4. EJECUCIÓN PRINCIPAL (main)
# ==============================================================================

if __name__ == "__main__":
    datos_atmosfera = modelo_atmosferico()
    graficar_apartado3(*datos_atmosfera)




# Apartado 4: Cinemática a partir de Telemetría (Derivación Numérica)

### Telemetría de Radar. Derivación numérica.

from numpy import zeros, linspace, array, sqrt, sin, gradient
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, RadioButtons


### 1. Derivadas numéricas (diferencias finitas de 3 puntos - orden 2).

def Derivatives_centrada(t, f):
    """
    Fórmula centrada (apuntes): df/dt(t_i) = (f[i+1] - f[i-1]) / (2*dt)
    En los extremos usa adelantada (i=0) y retrasada (i=N).
    """
    N = len(t) - 1
    dt = t[1] - t[0]
    df = zeros(N+1)

    df[0] = ( -3*f[0] + 4*f[1] - f[2] ) / ( 2*dt )
    for i in range(1, N):
        df[i] = ( f[i+1] - f[i-1] ) / ( 2*dt )
    df[N] = ( 3*f[N] - 4*f[N-1] + f[N-2] ) / ( 2*dt )

    return df


def Derivatives_adelantada(t, f):
    """
    Fórmula adelantada / avanzada (apuntes): df/dt(t_i) = (-3*f[i] + 4*f[i+1] - f[i+2]) / (2*dt)
    En los dos últimos nodos (N-1, N) cierra con retrasada al no haber puntos por delante.
    """
    N = len(t) - 1
    dt = t[1] - t[0]
    df = zeros(N+1)

    for i in range(0, N-1):
        df[i] = ( -3*f[i] + 4*f[i+1] - f[i+2] ) / ( 2*dt )
    df[N-1] = ( 3*f[N-1] - 4*f[N-2] + f[N-3] ) / ( 2*dt )
    df[N]   = ( 3*f[N]   - 4*f[N-1] + f[N-2] ) / ( 2*dt )

    return df


def Derivatives_retrasada(t, f):
    """
    Fórmula retrasada (apuntes): df/dt(t_i) = (3*f[i] - 4*f[i-1] + f[i-2]) / (2*dt)
    En los dos primeros nodos (0, 1) inicia con adelantada al no haber puntos por detrás.
    """
    N = len(t) - 1
    dt = t[1] - t[0]
    df = zeros(N+1)

    df[0] = ( -3*f[0] + 4*f[1] - f[2] ) / ( 2*dt )
    df[1] = ( -3*f[1] + 4*f[2] - f[3] ) / ( 2*dt )
    for i in range(2, N+1):
        df[i] = ( 3*f[i] - 4*f[i-1] + f[i-2] ) / ( 2*dt )

    return df


def Derivatives_numpy(t, f):
    """
    Derivada numérica estándar con NumPy (np.gradient).
    """
    return gradient(f, t)


### 2. Velocidades a partir de telemetría del radar.

def Radar_kinematics(t, x, y, metodo="centrada"):

    if metodo == "centrada":
        Vx = Derivatives_centrada(t, x)
        Vy = Derivatives_centrada(t, y)
    elif metodo == "adelantada":
        Vx = Derivatives_adelantada(t, x)
        Vy = Derivatives_adelantada(t, y)
    elif metodo == "retrasada":
        Vx = Derivatives_retrasada(t, x)
        Vy = Derivatives_retrasada(t, y)
    elif metodo == "numpy":
        Vx = Derivatives_numpy(t, x)
        Vy = Derivatives_numpy(t, y)

    V = sqrt( Vx**2 + Vy**2 )

    return Vx, Vy, V


### 3. Gráfica y resultados del Apartado 4

def Plot_Apartado4(ax, t, x, y, ax_slider, ax_radio):

    Vx_c, Vy_c, V_c = Radar_kinematics(t, x, y, "centrada")
    Vx_a, Vy_a, V_a = Radar_kinematics(t, x, y, "adelantada")
    Vx_r, Vy_r, V_r = Radar_kinematics(t, x, y, "retrasada")
    Vx_n, Vy_n, V_n = Radar_kinematics(t, x, y, "numpy")

    print("\nApartado 4: Cinemática del Radar")
    print(82*"-")
    print(f"{'t (s)':<8s}{'Vx_cent':<11s}{'Vy_cent':<11s}{'V_cent':<11s}{'V_adel':<11s}{'V_retras':<11s}{'V_numpy':<11s}")
    print(82*"-")

    for i in range(len(t)):
        print(f"{t[i]:<8.2f}{Vx_c[i]:<11.2f}{Vy_c[i]:<11.2f}{V_c[i]:<11.2f}"
              f"{V_a[i]:<11.2f}{V_r[i]:<11.2f}{V_n[i]:<11.2f}")
    
    print(82*"-")
    print("Velocidad inicial =", round(V_c[0], 2), "m/s")
    print("Velocidad en apogeo =", round(V_c[9], 2), "m/s")
    print("Velocidad final =", round(V_c[-1], 2), "m/s")
    print("Sentido físico: Vx disminuye considerablemente por la resistencia del aire y Vy es 0 en el apogeo (t=4.5 s).\n")

    metodo_actual = ["centrada"]

    ### Gráfica inicial
    def draw_plot(eps):
        perturbacion = eps * sin(3.0 * t)
        Vx_new, Vy_new, V_new = Radar_kinematics(t, x + perturbacion, y + perturbacion, metodo=metodo_actual[0])

        ax.clear()
        ax.plot(t, Vx_new, ".-", label="Vx")
        ax.plot(t, Vy_new, ".-", label="Vy")
        ax.plot(t, V_new,  ".-", label="V")
        ax.set_xlabel("t (s)")
        ax.set_ylabel("Velocidad (m/s)")
        ax.set_title(f"Cinemática del Radar con Perturbación ({metodo_actual[0].capitalize()})")
        ax.legend()
        ax.grid()

        texto = (
            f"V0 = {V_new[0]:.2f} m/s | V_apogeo = {V_new[9]:.2f} m/s | Vf = {V_new[-1]:.2f} m/s ($\\varepsilon$ = {eps:.1f} m)\n"
            f"Sentido físico: Vx baja por el drag y Vy = 0 en el apogeo."
        )
        ax.text(0.05, 0.05, texto, transform=ax.transAxes, bbox=dict(facecolor="white", alpha=0.8))

    draw_plot(0.0)

    ### Slider de perturbación, para modificar el error de lectura del radar (epsilon en metros).
    ax_slider.clear()
    slider_epsilon = Slider(ax_slider, "Error radar (m) ", 0.0, 3.0, valinit=0.0, valstep=0.2)

    ### Selector de tipo de derivación
    ax_radio.clear()
    radio_deriv = RadioButtons(ax_radio, ("centrada", "adelantada", "retrasada", "numpy"))

    ### Recálculo y actualización de las curvas en tiempo real
    def update(val):
        draw_plot(slider_epsilon.val)
        plt.pause(0.01)

    def update_radio(label):
        metodo_actual[0] = label
        draw_plot(slider_epsilon.val)
        plt.pause(0.01)

    slider_epsilon.on_changed(update)
    radio_deriv.on_clicked(update_radio)

    return slider_epsilon, radio_deriv


if __name__ == "__main__":

    t_tel = linspace(0, 8, 17)
    x_tel = array([0, 48, 93, 137, 178, 218, 256, 292, 326, 359, 390, 419, 448, 474, 500, 524, 547])
    y_tel = array([0, 85, 160, 225, 280, 325, 360, 385, 400, 405, 400, 385, 360, 325, 280, 225, 160])

    fig, ax = plt.subplots(figsize=(10, 6))
    plt.subplots_adjust(left=0.1, bottom=0.18, right=0.78)

    ax_slider = plt.axes([0.18, 0.03, 0.55, 0.03])
    ax_radio  = plt.axes([0.80, 0.45, 0.17, 0.22])

    slider, radio = Plot_Apartado4(ax, t_tel, x_tel, y_tel, ax_slider, ax_radio)
    plt.show()

# Apartado 5. Energía Disipada por la Atmósfera
import numpy as np

### Método numpy para integración numérica
v = np.sqrt(Vx**2 + Vy**2)
f = 0.5 * CDA * rho_apogeo * v**3
W_drag = np.trapezoid(f, t)
print("Trabajo de la resistencia aerodinamica:", W_drag)

### Método manual para integración numérica (por Simpson)
t_tel = np.linspace(0, 8, 17)
x_tel = np.array([0,48,93,137,178,218,256,292,326,359,390,419,448,474,500,524,547])
y_tel = np.array([0,85,160,225,280,325,360,385,400,405,400,385,360,325,280,225,160])

def partition(a, b, N):
    return array([a + (b-a)/N * i for i in range(0, N+1)])

def Simpson_rule(f, a, b, N):
    x = partition(a,b,N)
    y = f(x)
    dx = (b-a)/N
    return dx/3 * (y[0] + y[N] + 4*sum(y[1:N:2]) + 2*sum(y[2:N-1:2]))

def f_drag(t):
    Vx_t = interp(t, t_tel, Vx)
    Vy_t = interp(t, t_tel, Vy)
    v = sqrt(Vx_t**2 + Vy_t**2)
    return 0.5 * CDA * rho_apogeo * v**3

W_drag = Simpson_rule(f_drag, 0, tf, N)
print("Trabajo de la resistencia aerodinamica:", W_drag)

### Método manual para integración numérica (por el método de los trapecios)
from numpy import *

def partition(a, b, N):
    return array([a + (b-a)/N * i for i in range(0, N+1)])

def Trapezoidal_rule(f, a, b, N):
    x = partition(a,b,N)
    y = f(x)
    dx = (b-a)/N
    print(len(y))
    return dx/2 * (y[0] + y[N] + 2*sum(y[1:N]))

W_drag = Trapezoidal_rule(f_drag, 0, tf, N)
print("Trabajo de la resistencia aerodinamica:", W_drag)

# Apartado 6. Predicción del Impacto 

import numpy as np
from matplotlib.widgets import Slider

T0 = 5.0          # instante a partir del cual es valido el modelo (s)
V_DEFECTO = 35.0  # coeficiente lineal de descenso del enunciado (m/s)

### Modelo y derivada analítica

def altitud(t, v=V_DEFECTO):
    """Altitud y(t) en metros segun el modelo del equipo de aerodinamica."""
    s = t - T0
    return 400.0 - v * s - 150.0 * np.exp(-0.2 * s)


def derivada_altitud(t, v=V_DEFECTO):
    """y'(t) analitica = velocidad vertical (m/s). Evita diferencias finitas."""
    s = t - T0
    return -v + 30.0 * np.exp(-0.2 * s)

### Métodos de busqueda de raíces (devuelven raíz, historial, iteraciones)

def biseccion(f, a, b, tol=1e-10, itmax=200):
    """Biseccion: exige f(a)*f(b) < 0. Convergencia lineal pero garantizada."""
    fa, fb = f(a), f(b)
    if fa * fb > 0:
        raise ValueError("El intervalo [a,b] no encierra una raiz (mismo signo).")
    historial = []
    for it in range(1, itmax + 1):
        m = 0.5 * (a + b)
        fm = f(m)
        historial.append(m)
        if abs(b - a) < tol or fm == 0.0:
            break
        if fa * fm < 0:
            b, fb = m, fm
        else:
            a, fa = m, fm
    return m, historial, it


def newton_raphson(f, df, x0, tol=1e-10, itmax=100):
    """Newton-Raphson con derivada analitica. Convergencia cuadratica."""
    x = x0
    historial = [x]
    for it in range(1, itmax + 1):
        dfx = df(x)
        if dfx == 0:
            raise ZeroDivisionError("Derivada nula: Newton no puede continuar.")
        dx = -f(x) / dfx
        x += dx
        historial.append(x)
        if abs(dx) < tol:
            break
    return x, historial, it

### Cálculo con salida por consola

def calcular_impacto(v=V_DEFECTO, a=T0, b=30.0, x0=12.0, verbose=True):
    """Calcula t_impacto con ambos metodos y los compara."""
    f = lambda t: altitud(t, v)
    df = lambda t: derivada_altitud(t, v)

    t_bis, hist_bis, it_bis = biseccion(f, a, b)
    t_new, hist_new, it_new = newton_raphson(f, df, x0)

    if verbose:
        print(f"[Apdo 6] y({a:.0f}) = {f(a):.1f} m > 0 y y({b:.0f}) = {f(b):.1f} m < 0: "
              f"cambio de signo, hay una raiz en [{a:.0f}, {b:.0f}] s.")
        print(f"[Apdo 6] Biseccion: t_impacto = {t_bis:.6f} s ({it_bis} iteraciones).")
        print(f"[Apdo 6] Newton-Raphson (t0 = {x0}): t_impacto = {t_new:.6f} s "
              f"({it_new} iteraciones).")
        print(f"[Apdo 6] Diferencia entre metodos = {abs(t_bis - t_new):.2e} s: "
              f"ambos coinciden, el resultado es fiable.")
        print(f"[Apdo 6] La sonda toca el suelo {t_new - a:.2f} s despues de iniciar "
              f"el modelo de caida, con velocidad vertical "
              f"{df(t_new):.2f} m/s (impacto).")
    return {"t_bis": t_bis, "hist_bis": hist_bis, "it_bis": it_bis,
            "t_new": t_new, "hist_new": hist_new, "it_new": it_new,
            "v_impacto": df(t_new)}

### Vista de GUI

def montar_vista(fig, rect_graf=(0.30, 0.30, 0.66, 0.62),
                 rect_slider=(0.30, 0.12, 0.55, 0.04),
                 rect_conv=(0.30, 0.20, 0.66, 0.0)):
    """
    Crea ejes, texto y Slider del apartado 6 sobre la figura 'fig'.
    Devuelve (lista_de_artistas_para_mostrar_u_ocultar, slider).
    main.py debe guardar el slider (si no, Python lo recolecta y deja de responder).
    """
    ax = fig.add_axes(rect_graf)
    ax_sl = fig.add_axes(rect_slider)
    slider = Slider(ax_sl, "v descenso (m/s)", 20.0, 60.0, valinit=V_DEFECTO)

    t = np.linspace(T0, 25, 400)

    def dibujar(v):
        ax.clear()
        res = calcular_impacto(v, verbose=False)
        t_imp = res["t_new"]
        ax.plot(t, altitud(t, v), lw=2, label="y(t) modelo")
        ax.axhline(0, color="k", lw=1)
        ax.plot(res["hist_new"], [altitud(x, v) for x in res["hist_new"]],
                "o--", color="tab:orange", ms=5, label="iteraciones Newton")
        ax.axvline(t_imp, color="r", ls=":")
        ax.plot(t_imp, 0, "r*", ms=15, label="impacto")
        ax.set_xlabel("t (s)")
        ax.set_ylabel("y (m)")
        ax.set_title("Apartado 6: prediccion del impacto")
        ax.grid(alpha=0.3)
        ax.legend(loc="upper right")
        ax.text(0.03, 0.05,
                f"t_impacto (Newton)    = {t_imp:.4f} s  ({res['it_new']} it.)\n"
                f"t_impacto (Biseccion) = {res['t_bis']:.4f} s  ({res['it_bis']} it.)\n"
                f"v_vertical al impacto = {res['v_impacto']:.2f} m/s\n"
                "Interpretacion: instante en que la sonda toca el suelo.",
                transform=ax.transAxes, fontsize=9, family="monospace",
                bbox=dict(boxstyle="round", fc="lightyellow", alpha=0.9))
        fig.canvas.draw_idle()

    slider.on_changed(dibujar)
    dibujar(V_DEFECTO)
    return [ax, ax_sl], slider

### Ejecución independiente (prueba del apartado)

if __name__ == "__main__":
    import matplotlib.pyplot as plt
    calcular_impacto()
    fig = plt.figure(figsize=(10, 6))
    _, sl = montar_vista(fig)
    plt.show()
