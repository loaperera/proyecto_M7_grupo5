# proyecto_programacion
# Apartado 1: Calibración de la plataforma de lanzamiento (Sistema Lineal)

# Apartado 2: Caracterización Aerodinámica (Regresión Lineal)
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

# Apartado 3: Modelo Atmosférico Local (Interpolación 1D)
from numpy import array, linspace, zeros, dot
import matplotlib.pyplot as plt

### Evaluación de los polinomios de Lagrange y sus derivadas en xp.
def Lagrange_polynomials(x, xp):

### Evaluamos los polinomios de Lagrange y sus derivadas en xp a partir de los nodos x.
    N = len(x) - 1
    Lagrange = zeros((N+1, N+1, N+1))

### j indica cada uno de los distintos polinomios de Lagrange
    for j in range(N+1):
### El polinomio de Lagrange j de orden 0 es igual a 1
        Lagrange[0, j, 0] = 1
        n = 1
        for i in range(N+1):
            if i != j:
### El orden del polinomio aumenta solo cuando se considera el nodo x[i] (i != j)
                for k in range(N, -1, -1): # k es el orden de derivación
                    Lagrange[k, j, n] = ( Lagrange[k, j, n-1] * (xp - x[i]) + k * Lagrange[k-1, j, n-1] ) / ( x[j] - x[i] )
                n = n + 1
    return Lagrange[:, :, n-1]

### Interpolación 1D de la densidad ISA en una altitud objetivo.
def interpolar_densidad_isa(altitudes_isa, densidades_isa, h_objetivo):
    L = Lagrange_polynomials(altitudes_isa, h_objetivo)
    return dot(L[0, :], densidades_isa)

### Calcula la densidad del aire en el apogeo (h = 405 m) y genera la curva interpolada.
def modelo_atmosferico():
    
### Atmósfera Estándar (ISA): Altitud (m) y Densidad (kg/m^3)
    altitudes_isa = array([0, 500, 1000, 1500, 2000, 2500])
    densidades_isa = array([1.225, 1.167, 1.112, 1.058, 1.007, 0.957])

### Cálculo de la densidad en el apogeo
    h_apogeo = 405.0
    rho_apogeo = interpolar_densidad_isa(altitudes_isa, densidades_isa, h_apogeo)
    print("Densidad del aire en el apogeo (h = 405 m) =", rho_apogeo, "kg/m^3")
    print("Interpretación física: A 405 m de altitud la densidad del aire disminuye ligeramente respecto al nivel del mar (1.225 kg/m^3), reduciendo la resistencia aerodinámica en el apogeo.")

### Puntos del polinomio interpolante para representar la curva
    M = 100
    hm = linspace(0, 2500, M)
    rhom = zeros(M)
    for i in range(M):
        rhom[i] = interpolar_densidad_isa(altitudes_isa, densidades_isa, hm[i])

    return altitudes_isa, densidades_isa, hm, rhom, h_apogeo, rho_apogeo

### Validación
def test_apartado3():
    altitudes_isa, densidades_isa, hm, rhom, h_apogeo, rho_apogeo = modelo_atmosferico()

### Validación en un nodo conocido (h = 500 m -> rho = 1.167 kg/m^3)
    rho_test = interpolar_densidad_isa(altitudes_isa, densidades_isa, 500.0)
    print("Test validación en nodo h = 500 m (error) =", abs(rho_test - 1.167))
### Representación gráfica
    plt.plot(altitudes_isa, densidades_isa, 'o', label='Datos ISA')
    plt.plot(hm, rhom, '-', label='Interpolante de Lagrange')
    plt.plot(h_apogeo, rho_apogeo, 'rs', label='Apogeo (h = 405 m)')
    plt.xlabel('Altitud h (m)')
    plt.ylabel('Densidad (kg/m^3)')
    plt.legend()
    plt.show()

if __name__ == "__main__":
    test_apartado3()
    
# Apartado 4: Cinemática a partir de Telemetría (Derivación Numérica)

### Telemetría de Radar. Derivación numérica.

from numpy import zeros, linspace, array, sqrt, sin
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

### Derivada numérica (diferencias finitas).

def Derivatives(t, f):

    N = len(t) - 1
    dt = t[1] - t[0]
    df = zeros(N+1)

    df[0] = ( -3*f[0] + 4*f[1] - f[2] ) / ( 2*dt )
    for i in range(1, N):
        df[i] = ( f[i+1] - f[i-1] ) / ( 2*dt )
    df[N] = ( 3*f[N] - 4*f[N-1] + f[N-2] ) / ( 2*dt )

    return df
    
### Velocidades a partir de telemetría del radar.

def Radar_kinematics(t, x, y):

    Vx = Derivatives(t, x)
    Vy = Derivatives(t, y)
    V  = sqrt( Vx**2 + Vy**2 )

    return Vx, Vy, V

### Gráfica y resultados del Apartado 4

def Plot_Apartado4(ax, t, x, y, ax_slider):

    Vx, Vy, V = Radar_kinematics(t, x, y)

    print("\nApartado 4: Cinemática del Radar")
    print(48*"-")
    print(f"{'t (s)':<10s}{'Vx (m/s)':<13s}{'Vy (m/s)':<13s}{'V (m/s)':<13s}")
    print(48*"-")

    for i in range(len(t)):
        print(f"{t[i]:<10.2f}{Vx[i]:<13.2f}{Vy[i]:<13.2f}{V[i]:<13.2f}")
    
    print(48*"-")
    print("Velocidad inicial =", round(V[0], 2), "m/s")
    print("Velocidad en apogeo =", round(V[9], 2), "m/s")
    print("Velocidad final =", round(V[-1], 2), "m/s")
    print("Sentido físico: Vx disminuye por la resistencia del aire y Vy es 0 en el apogeo (t=4.5 s).\n")

### Gráfica inicial
    def draw_plot(eps):
        perturbacion = eps * sin(3.0 * t)
        Vx_new, Vy_new, V_new = Radar_kinematics(t, x + perturbacion, y + perturbacion)

        ax.clear()
        ax.plot(t, Vx_new, ".-", label="Vx")
        ax.plot(t, Vy_new, ".-", label="Vy")
        ax.plot(t, V_new,  ".-", label="V")
        ax.set_xlabel("t (s)")
        ax.set_ylabel("Velocidad (m/s)")
        ax.set_title("Apartado 4: Cinemática del Radar")
        ax.legend()
        ax.grid()

        texto = f"V0 = {V_new[0]:.2f} m/s | V_apogeo = {V_new[9]:.2f} m/s | Vf = {V_new[-1]:.2f} m/s ($\\varepsilon$ = {eps:.1f} m)\nSentido físico: Vx baja por el drag y Vy = 0 en el apogeo."
        ax.text(0.05, 0.05, texto, transform=ax.transAxes, bbox=dict(facecolor="white", alpha=0.8))

    draw_plot(0.0)

### Slider de perturbación (para modificar el error de lectura del radar (epsilon en metros))
    ax_slider.clear()
    slider_epsilon = Slider(ax_slider, "Error radar (m) ", 0.0, 3.0, valinit=0.0, valstep=0.2)

### Recálculo y actualización de las curvas en tiempo real
   
    def update(val):
        draw_plot(slider_epsilon.val)
        plt.pause(0.01)

    slider_epsilon.on_changed(update)

    return slider_epsilon

if __name__ == "__main__":

    t_tel = linspace(0, 8, 17)
    x_tel = array([0, 48, 93, 137, 178, 218, 256, 292, 326, 359, 390, 419, 448, 474, 500, 524, 547])
    y_tel = array([0, 85, 160, 225, 280, 325, 360, 385, 400, 405, 400, 385, 360, 325, 280, 225, 160])
    fig, ax = plt.subplots()
    ax_slider = plt.axes([0.22, 0.02, 0.63, 0.03])
    slider = Plot_Apartado4(ax, t_tel, x_tel, y_tel, ax_slider)
    plt.show()

# Apartado 5: Energía Disipada por la Atmósfera (Integración Numérica)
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

# Apartado 6: Predicción del Impacto (Búsqueda de Raíces)

import numpy as np
from matplotlib.widgets import Slider

T0 = 5.0          # instante a partir del cual es valido el modelo (s)
V_DEFECTO = 35.0  # coeficiente lineal de descenso del enunciado (m/s)

# 1. Modelo y derivada analitica

def altitud(t, v=V_DEFECTO):
    """Altitud y(t) en metros segun el modelo del equipo de aerodinamica."""
    s = t - T0
    return 400.0 - v * s - 150.0 * np.exp(-0.2 * s)


def derivada_altitud(t, v=V_DEFECTO):
    """y'(t) analitica = velocidad vertical (m/s). Evita diferencias finitas."""
    s = t - T0
    return -v + 30.0 * np.exp(-0.2 * s)

# 2. Metodos de busqueda de raices (devuelven raiz, historial, iteraciones)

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

# 3. Calculo con salida por consola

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

# 4. Vista de GUI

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

# Ejecucion independiente (prueba del apartado)

if __name__ == "__main__":
    import matplotlib.pyplot as plt
    calcular_impacto()
    fig = plt.figure(figsize=(10, 6))
    _, sl = montar_vista(fig)
    plt.show()
