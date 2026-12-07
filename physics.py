import numpy as np
from maths import Gauss, Numpy_regression, interpolacion_vandermonde, Derivatives_numpy, Numpy_integration, newton_raphson
from data import M_calib, V_medido, q_tunel, F_drag_tunel, altitudes_isa, densidades_isa, t_tel, x_tel, y_tel, V_DEFAULT_AP6 

# Calibración de la plataforma de lanzamiento

def resolver_acelerometro():
    a = Gauss(M_calib, V_medido)
    return a

# Caracterización aerodinámica

def calcular_parametro_CDA():
    CDA = Numpy_regression(q_tunel, F_drag_tunel)
    return CDA

# Modelo atmosférico local

def densidad_aire_apogeo():
    h_apogeo = 405.0
    rho_apogeo = interpolacion_vandermonde(altitudes_isa, densidades_isa, h_apogeo)
    return rho_apogeo

# Cinemática a partir de telemetría

def componentes_velocidad():
    Vx = Derivatives_numpy(t_tel, x_tel)
    Vy = Derivatives_numpy(t_tel, y_tel)
    V = np.sqrt(Vx**2 + Vy**2)
    return (Vx, Vy, V)

# Energía disipada por la atmósfera

def f_drag(t=None):
    Vx, Vy, _ = componentes_velocidad()
    t_tel = np.linspace(0, 8, 17)
    if t is None:
        t = t_tel
    t = np.asarray(t, dtype=float)
    Vx_t = np.interp(t, t_tel, Vx)
    Vy_t = np.interp(t, t_tel, Vy)
    v = np.sqrt(Vx_t**2 + Vy_t**2)
    CDA = calcular_parametro_CDA()
    rho_apogeo = densidad_aire_apogeo()
    return 0.5 * CDA * rho_apogeo * v**3

def trabajo_total():
    t = t_tel
    f_vals = f_drag(t)
    W_drag = Numpy_integration(f_vals, t)
    return W_drag

# Predicción del impacto

def altitud(t, v=V_DEFAULT_AP6):
    """Altitud y(t) en metros segun el modelo del equipo de aerodinamica."""
    T0 = 5.0
    s = t - T0
    return 400.0 - v * s - 150.0 * np.exp(-0.2 * s)

def derivada_altitud(t, v=V_DEFAULT_AP6):
    """y'(t) analitica = velocidad vertical (m/s). Evita diferencias finitas."""
    T0 = 5.0
    s = t - T0
    return -v + 30.0 * np.exp(-0.2 * s)

def calcular_instante_impacto(v=V_DEFAULT_AP6, x0=15.0):
    f = lambda t: altitud(t, v=v)
    df = lambda t: derivada_altitud(t, v=v)
    t, _, _ = newton_raphson(f, df, x0=x0)
    return float(t)
