import numpy as np
from maths import Gauss, Numpy_regression, interpolacion_vandermonde, Derivatives_numpy, Numpy_integration, newton_raphson

# Calibración de la plataforma de lanzamiento

def resolver_acelerometro():
    M_calib = np.array([[1.05, 0.02, -0.01], [0.01, 0.98, 0.03], [-0.02, 0.01, 1.02]])
    V_medido = np.array([15.2, -4.5, 98.1])
    a = Gauss(M_calib, V_medido)
    return a

# Caracterización aerodinámica

def calcular_parametro_CDA():
    q_tunel = np.array([500, 1000, 1500, 2000, 2500, 3000])
    F_drag_tunel = np.array([12.1, 25.3, 37.8, 51.0, 62.5, 76.2])
    CDA = Numpy_regression(q_tunel, F_drag_tunel)
    return CDA

# Modelo atmosférico local

def densidad_aire_apogeo():
    altitudes_isa = np.array([0, 500, 1000, 1500, 2000, 2500])
    densidades_isa = np.array([1.225, 1.167, 1.112, 1.058, 1.007, 0.957])
    h_apogeo = 405.0
    rho_apogeo = interpolacion_vandermonde(altitudes_isa, densidades_isa, h_apogeo)
    return rho_apogeo

# Cinemática a partir de telemetría

def componentes_velocidad():
    t_tel = np.linspace(0, 8, 17)
    x_tel = np.array([0, 48, 93, 137, 178, 218, 256, 292, 326, 359, 390, 419, 448, 474, 500, 524, 547])
    y_tel = np.array([0, 85, 160, 225, 280, 325, 360, 385, 400, 405, 400, 385, 360, 325, 280, 225, 160])
    Vx = Derivatives_numpy(t_tel, x_tel)
    Vy = Derivatives_numpy(t_tel, y_tel)
    V = np.sqrt(Vx**2 + Vy**2)
    return (Vx, Vy, V)

# Energía disipada por la atmósfera

def f_drag(t=None):
    Vx, Vy, _ = componentes_velocidad()
    t_tel = np.linspace(0, 8, 17)
    if t is None:
        t = np.linspace(0, 8, 17)
    t = np.asarray(t, dtype=float)
    Vx_t = np.interp(t, t_tel, Vx)
    Vy_t = np.interp(t, t_tel, Vy)
    v = np.sqrt(Vx_t**2 + Vy_t**2)
    CDA = calcular_parametro_CDA()
    rho_apogeo = densidad_aire_apogeo()
    return 0.5 * CDA * rho_apogeo * v**3

def trabajo_total():
    t = np.linspace(0, 8, 17)
    f_vals = f_drag(t)
    W_drag = Numpy_integration(f_vals, t)
    return W_drag

# Predicción del impacto

def altitud(t, v=35.0):
    """Altitud y(t) en metros segun el modelo del equipo de aerodinamica."""
    T0 = 5.0
    s = t - T0
    return 400.0 - v * s - 150.0 * np.exp(-0.2 * s)

def derivada_altitud(t, v=35.0):
    """y'(t) analitica = velocidad vertical (m/s). Evita diferencias finitas."""
    T0 = 5.0
    s = t - T0
    return -v + 30.0 * np.exp(-0.2 * s)

def calcular_instante_impacto(v=35.0, x0=15.0):
    f = lambda t: altitud(t, v=v)
    df = lambda t: derivada_altitud(t, v=v)
    t, _, _ = newton_raphson(f, df, x0=x0)
    return float(t)
