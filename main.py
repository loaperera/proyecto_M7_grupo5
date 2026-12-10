import dashboard
import validation

if __name__ == "__main__":
    dashboard.dashboard_gui()
    # Apartado 1
    if validation.validation_resolver_acelerometro():
            sol_1 = validation.decimales_comunes(validation.datos_apartado_1())
            print(f"Apartado 1: La aceleración es a = {sol_1} m/s² para todos los métodos comprobados")
    else:
            print("La validación del apartado 1 ha fallado (False)")
    
        # Apartado 2
    if validation.validation_calcular_parametro_CDA():
            sol_2 = validation.decimales_comunes(validation.datos_apartado_2())
            print(f"Apartado 2: El parámetro es CDA = {sol_2} m² para todos los métodos comprobados")
    else:
            print("La validación del apartado 2 ha fallado (False)")
    
        # Apartado 3
    if validation.validation_densidad_aire_apogeo():
            sol_3 = validation.decimales_comunes(validation.datos_apartado_3())
            print(f"Apartado 3: La densidad del aire en el apogeo es ρ = {sol_3} kg/m³ para todos los métodos comprobados")
    else:
            print("La validación del apartado 3 ha fallado (False)")
    
        # Apartado 4
    if validation.validation_componentes_velocidad():
            vxs, vys, vs = validation.datos_apartado_4()
            sol_4 = (
                f"Vx={validation.decimales_comunes(vxs)}, "
                f"Vy={validation.decimales_comunes(vys)}, "
                f"V={validation.decimales_comunes(vs)}"
            )
            print(f"Apartado 4: Las componentes de la velocidad son {sol_4} m/s para todos los métodos comprobados")
    else:
            print("La validación del apartado 4 ha fallado (False)")
    
        # Apartado 5
    if validation.validation_trabajo_total():
            sol_5 = validation.decimales_comunes(validation.datos_apartado_5())
            print(f"Apartado 5: El trabajo total es W = {sol_5} J para todos los métodos comprobados")
    else:
            print("La validación del apartado 5 ha fallado (False)")
    
        # Apartado 6
    if validation.validation_calcular_instante_impacto():
            sol_6 = validation.decimales_comunes(validation.datos_apartado_6())
            print(f"Apartado 6: El instante de impacto es t = {sol_6} s para todos los métodos comprobados")
    else:
            print("La validación del apartado 6 ha fallado (False)")
