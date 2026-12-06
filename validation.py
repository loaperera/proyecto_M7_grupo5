import numpy as np
from maths import (
    Gauss,
    my_Gauss,
    factorizacion_lu,
    my_Jacobi,
    Gauss_Seidel,
    Numpy_regression,
    my_regression,
    interpolacion_numpy,
    interpolacion_vandermonde,
    interpolacion_lagrange,
    Derivatives_numpy,
    Derivatives_centrada,
    Derivatives_adelantada,
    Derivatives_retrasada,
    Numpy_integration,
    Trapezoidal_rule,
    Simpson_rule,
    newton_raphson,
    biseccion,
    secante,
)
from physics import (
    resolver_acelerometro,
    calcular_parametro_CDA,
    densidad_aire_apogeo,
    componentes_velocidad,
    f_drag,
    trabajo_total,
    altitud,
    derivada_altitud,
    calcular_instante_impacto,
)


def validation(valores, tol=1e-3, rtol=0.0):
    """Comprueba que todos los arrays/escalares de una lista coincidan dentro de atol/rtol."""
    base = np.asarray(valores[0], dtype=float)
    return all(np.allclose(base, np.asarray(v, dtype=float), rtol=rtol, atol=tol) for v in valores[1:])


def decimales_comunes(valores, max_dec=10):
    """
    Determina el máximo número de decimales en los que todos los métodos
    coinciden al redondear a d cifras decimales, y devuelve la solución formateada
    con exactamente esos decimales.
    """
    arrays = [np.asarray(v, dtype=float) for v in valores]
    dec_comunes = 0

    for d in range(max_dec, -1, -1):
        redondeados = [np.round(a, d) for a in arrays]
        if all(np.array_equal(redondeados[0], r) for r in redondeados[1:]):
            dec_comunes = d
            break

    ref = np.round(arrays[0], dec_comunes)
    if ref.ndim == 0:
        return f"{float(ref):.{dec_comunes}f}"
    return np.array2string(
        ref,
        formatter={"float_kind": lambda x: f"{x:.{dec_comunes}f}"},
        separator=", ",
    )


# 1. Calibración de la plataforma de lanzamiento
def datos_apartado_1():
    M_calib = np.array([
        [1.05, 0.02, -0.01],
        [0.01, 0.98, 0.03],
        [-0.02, 0.01, 1.02],
    ])
    V_medido = np.array([15.2, -4.5, 98.1])
    return [
        resolver_acelerometro(),
        Gauss(M_calib, V_medido),
        my_Gauss(M_calib, V_medido),
        factorizacion_lu(M_calib, V_medido),
        my_Jacobi(M_calib, V_medido),
        Gauss_Seidel(M_calib, V_medido),
    ]


def validation_resolver_acelerometro(tol=1e-3, rtol=0.0):
    return bool(validation(datos_apartado_1(), tol=tol, rtol=rtol))


# 2. Caracterización aerodinámica
def datos_apartado_2():
    q_tunel = np.array([500, 1000, 1500, 2000, 2500, 3000], dtype=float)
    F_drag_tunel = np.array([12.1, 25.3, 37.8, 51.0, 62.5, 76.2], dtype=float)
    return [
        calcular_parametro_CDA(),
        my_regression(q_tunel, F_drag_tunel, N=1)[0],
        Numpy_regression(q_tunel, F_drag_tunel),
    ]


def validation_calcular_parametro_CDA(tol=1e-3, rtol=0.0):
    return bool(validation(datos_apartado_2(), tol=tol, rtol=rtol))


# 3. Modelo atmosférico local
def datos_apartado_3():
    altitudes_isa = np.array([0, 500, 1000, 1500, 2000, 2500], dtype=float)
    densidades_isa = np.array([1.225, 1.167, 1.112, 1.058, 1.007, 0.957], dtype=float)
    h_apogeo = 405.0
    return [
        densidad_aire_apogeo(),
        interpolacion_numpy(altitudes_isa, densidades_isa, h_apogeo),
        interpolacion_vandermonde(altitudes_isa, densidades_isa, h_apogeo),
        interpolacion_lagrange(altitudes_isa, densidades_isa, h_apogeo),
    ]


def validation_densidad_aire_apogeo(tol=1e-3, rtol=0.0):
    return bool(validation(datos_apartado_3(), tol=tol, rtol=rtol))


# 4. Cinemática a partir de telemetría
def datos_apartado_4():
    t_tel = np.linspace(0, 8, 17)
    x_tel = np.array([0, 48, 93, 137, 178, 218, 256, 292, 326, 359, 390, 419, 448, 474, 500, 524, 547], dtype=float)
    y_tel = np.array([0, 85, 160, 225, 280, 325, 360, 385, 400, 405, 400, 385, 360, 325, 280, 225, 160], dtype=float)

    vx_ref, vy_ref, v_ref = componentes_velocidad()

    vx_cent = Derivatives_centrada(t_tel, x_tel)
    vy_cent = Derivatives_centrada(t_tel, y_tel)
    v_cent = np.sqrt(vx_cent**2 + vy_cent**2)

    vx_adel = Derivatives_adelantada(t_tel, x_tel)
    vy_adel = Derivatives_adelantada(t_tel, y_tel)
    v_adel = np.sqrt(vx_adel**2 + vy_adel**2)

    vx_retr = Derivatives_retrasada(t_tel, x_tel)
    vy_retr = Derivatives_retrasada(t_tel, y_tel)
    v_retr = np.sqrt(vx_retr**2 + vy_retr**2)

    vx_np = Derivatives_numpy(t_tel, x_tel)
    vy_np = Derivatives_numpy(t_tel, y_tel)
    v_np = np.sqrt(vx_np**2 + vy_np**2)

    return (
        [vx_ref, vx_cent, vx_adel, vx_retr, vx_np],
        [vy_ref, vy_cent, vy_adel, vy_retr, vy_np],
        [v_ref, v_cent, v_adel, v_retr, v_np],
    )


def validation_componentes_velocidad(tol=5.0, rtol=0.05):
    vxs, vys, vs = datos_apartado_4()
    return bool(
        validation(vxs, tol=tol, rtol=rtol)
        and validation(vys, tol=tol, rtol=rtol)
        and validation(vs, tol=tol, rtol=rtol)
    )


# 5. Energía disipada por la atmósfera
def datos_apartado_5():
    t = np.linspace(0, 8, 17)
    N = len(t) - 1
    f_vals = f_drag(t)
    return [
        trabajo_total(),
        Numpy_integration(f_vals, t),
        Trapezoidal_rule(f_drag, t[0], t[-1], N),
        Simpson_rule(f_drag, t[0], t[-1], N),
    ]


def validation_trabajo_total(tol=1e-2, rtol=0.05):
    return bool(validation(datos_apartado_5(), tol=tol, rtol=rtol))


# 6. Predicción del impacto
def datos_apartado_6(v=35.0, x0=15.0):
    f = lambda t: altitud(t, v=v)
    df = lambda t: derivada_altitud(t, v=v)
    t_ref = calcular_instante_impacto(v=v, x0=x0)
    t_nr, _, _ = newton_raphson(f, df, x0=x0)
    t_bis, _, _ = biseccion(f, 5.0, 25.0)
    t_sec, _, _ = secante(f, x0 - 1.0, x0)
    return [t_ref, t_nr, t_bis, t_sec]


def validation_calcular_instante_impacto(v=35.0, x0=15.0, tol=1e-3, rtol=0.0):
    return bool(validation(datos_apartado_6(v=v, x0=x0), tol=tol, rtol=rtol))


if __name__ == "__main__":
    # Apartado 1
    if validation_resolver_acelerometro():
        sol_1 = decimales_comunes(datos_apartado_1())
        print(f"Apartado 1: La aceleración es a = {sol_1} m/s² para todos los métodos comprobados")
    else:
        print("La validación del apartado 1 ha fallado (False)")

    # Apartado 2
    if validation_calcular_parametro_CDA():
        sol_2 = decimales_comunes(datos_apartado_2())
        print(f"Apartado 2: El parámetro es CDA = {sol_2} m² para todos los métodos comprobados")
    else:
        print("La validación del apartado 2 ha fallado (False)")

    # Apartado 3
    if validation_densidad_aire_apogeo():
        sol_3 = decimales_comunes(datos_apartado_3())
        print(f"Apartado 3: La densidad del aire en el apogeo es ρ = {sol_3} kg/m³ para todos los métodos comprobados")
    else:
        print("La validación del apartado 3 ha fallado (False)")

    # Apartado 4
    if validation_componentes_velocidad():
        vxs, vys, vs = datos_apartado_4()
        sol_4 = (
            f"Vx={decimales_comunes(vxs)}, "
            f"Vy={decimales_comunes(vys)}, "
            f"V={decimales_comunes(vs)}"
        )
        print(f"Apartado 4: Las componentes de la velocidad son {sol_4} m/s para todos los métodos comprobados")
    else:
        print("La validación del apartado 4 ha fallado (False)")

    # Apartado 5
    if validation_trabajo_total():
        sol_5 = decimales_comunes(datos_apartado_5())
        print(f"Apartado 5: El trabajo total es W = {sol_5} J para todos los métodos comprobados")
    else:
        print("La validación del apartado 5 ha fallado (False)")

    # Apartado 6
    if validation_calcular_instante_impacto():
        sol_6 = decimales_comunes(datos_apartado_6())
        print(f"Apartado 6: El instante de impacto es t = {sol_6} s para todos los métodos comprobados")
    else:
        print("La validación del apartado 6 ha fallado (False)")