import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.widgets import Button, Slider
import numpy as np
import physics
import maths

STYLE = {
    "figsize": (14.5, 8.8),
    "margins": {"left": 0.34, "right": 0.95, "top": 0.87, "bottom": 0.19},
    "f_title": 15, "f_label": 13, "f_tick": 11.5, "f_leg": 11, "f_info": 11.5, "f_btn": 10.5, "f_sld": 11.5,
    "orange": "#ff7f0e", "orange_bg": "#ffe8d1", "red": "#d62728", "blue": "#1f77b4", "green": "#2ca02c", "purple": "#9467bd",
}

Q_TUNEL = np.array([500, 1000, 1500, 2000, 2500, 3000], dtype=float)
F_DRAG_TUNEL = np.array([12.1, 25.3, 37.8, 51.0, 62.5, 76.2], dtype=float)
ALT_ISA = np.array([0, 500, 1000, 1500, 2000, 2500], dtype=float)
RHO_ISA = np.array([1.225, 1.167, 1.112, 1.058, 1.007, 0.957], dtype=float)
T_TEL = np.linspace(0, 8, 17)
Y_TEL = np.array([0, 85, 160, 225, 280, 325, 360, 385, 400, 405, 400, 385, 360, 325, 280, 225, 160], dtype=float)


def _info_box(ax, x, y, text, edge, bg):
    ax.text(x, y, text, transform=ax.transAxes, fontsize=STYLE["f_info"], va="top",
            bbox={"boxstyle": "round,pad=0.55", "facecolor": bg, "edgecolor": edge, "alpha": 0.95})


def dashboard_gui(results=None):
    m = STYLE["margins"]
    fig, ax = plt.subplots(figsize=STYLE["figsize"])
    fig.canvas.manager.set_window_title("Análisis de Trayectoria Balística con resistencia aerodinámica")
    plt.subplots_adjust(left=m["left"], right=m["right"], top=m["top"], bottom=m["bottom"])

    state = {"sec": 1, "h": 405.0, "v": 35.0}
    ax_h = plt.axes([0.42, 0.055, 0.50, 0.035], facecolor=STYLE["orange_bg"])
    slider_h = Slider(ax_h, "Altitud h [m]", 0.0, 2500.0, valinit=state["h"], valstep=5.0, color=STYLE["orange"])
    slider_h.label.set_fontsize(STYLE["f_sld"])
    slider_h.label.set_fontweight("bold")
    slider_h.valtext.set_fontsize(STYLE["f_sld"])

    def draw():
        ax.clear()
        sec, h_val = state["sec"], state["h"]
        ax_h.set_visible(sec == 3)
        ax.tick_params(axis="both", labelsize=STYLE["f_tick"])
        ax.grid(True, linestyle="--", alpha=0.6)

        if sec == 1:
            a = physics.resolver_acelerometro()
            bars = ax.bar(["Componente longitudinal ($a_x$)", "Componente horizontal ($a_y$)", "Componente vertical ($a_z$)"],
                          a, color=[STYLE["green"], STYLE["red"], STYLE["blue"]], edgecolor="black", width=0.45)
            ax.axhline(0.0, color="black", linewidth=0.9)
            ax.set_title("Apartado 1. Calibración de la plataforma de lanzamiento (Sistema lineal)", fontsize=STYLE["f_title"], fontweight="bold", pad=12)
            ax.set_xlabel("Componentes del acelerómetro", fontsize=STYLE["f_label"])
            ax.set_ylabel("Aceleración [$\\mathrm{m/s^2}$]", fontsize=STYLE["f_label"])
            ax.set_ylim(-25.0, 128.0)
            ax.legend(handles=[
                Patch(facecolor=STYLE["red"], edgecolor="black", label="Rojo: Componente horizontal"),
                Patch(facecolor=STYLE["blue"], edgecolor="black", label="Azul: Componente vertical"),
                Patch(facecolor=STYLE["green"], edgecolor="black", label="Verde: Componente longitudinal"),
            ], loc="upper left", fontsize=STYLE["f_leg"])
            for b, val in zip(bars, a):
                ax.text(b.get_x() + b.get_width() / 2.0, val + (3.5 if val >= 0 else -11.0), f"{val:.2f} $\\mathrm{{m/s^2}}$",
                        ha="center", va="bottom", fontsize=STYLE["f_tick"], fontweight="bold")
            _info_box(ax, 0.03, 0.66, f"Resultados numéricos\n• Longitudinal ($a_x$): {a[0]:.4f} $\\mathrm{{m/s^2}}$\n• Horizontal ($a_y$): {a[1]:.4f} $\\mathrm{{m/s^2}}$\n• Vertical ($a_z$): {a[2]:.4f} $\\mathrm{{m/s^2}}$\n• Módulo $|\\vec{{a}}|$: {np.linalg.norm(a):.4f} $\\mathrm{{m/s^2}}$", STYLE["blue"], "#f0f4f8")

        elif sec == 2:
            cda = float(physics.calcular_parametro_CDA())
            _, b_lin = np.polyfit(Q_TUNEL, F_DRAG_TUNEL, deg=1)
            q_fine = np.linspace(Q_TUNEL.min(), Q_TUNEL.max(), 200)
            ax.scatter(Q_TUNEL, F_DRAG_TUNEL, color=STYLE["orange"], s=85, zorder=5, label="Datos del túnel de viento")
            ax.plot(q_fine, cda * q_fine, color=STYLE["blue"], linewidth=2.5, label="Regresión lineal $F_D = C_D A \\cdot q + b$")
            ax.set_title("Apartado 2. Caracterización aerodinámica (Regresión lineal)", fontsize=STYLE["f_title"], fontweight="bold", pad=12)
            ax.set_xlabel("Presión dinámica $q$ [$\\mathrm{Pa}$]", fontsize=STYLE["f_label"])
            ax.set_ylabel("Fuerza de resistencia $F_D$ [$\\mathrm{N}$]", fontsize=STYLE["f_label"])
            ax.legend(loc="upper left", fontsize=STYLE["f_leg"])
            _info_box(ax, 0.03, 0.72, f"Resultados numéricos\n• Coeficiente $C_D A$ (pendiente): {cda:.6f} $\\mathrm{{m^2}}$\n• Ordenada en el origen ($b$): {b_lin:.4f} $\\mathrm{{N}}$", STYLE["orange"], "#fff8f0")

        elif sec == 3:
            h_fine = np.linspace(ALT_ISA.min(), ALT_ISA.max(), 200)
            rho_q = float(physics.interpolacion_numpy(ALT_ISA, RHO_ISA, h_val))
            ax.plot(h_fine, physics.interpolacion_numpy(ALT_ISA, RHO_ISA, h_fine), color=STYLE["blue"], linewidth=2.5, label="Curva interpolada $\\rho(h)$")
            ax.scatter(ALT_ISA, RHO_ISA, color="black", s=70, zorder=5, label="Nodos ISA")
            ax.scatter([h_val], [rho_q], color=STYLE["orange"], s=180, marker="*", zorder=6, label=f"Altitud $h = {h_val:.0f}\\ \\mathrm{{m}}$")
            ax.axvline(h_val, color=STYLE["orange"], linestyle=":", linewidth=1.5, alpha=0.9)
            ax.axhline(rho_q, color=STYLE["orange"], linestyle=":", linewidth=1.5, alpha=0.9)
            ax.set_title("Apartado 3. Modelo atmosférico local (Interpolación 1D)", fontsize=STYLE["f_title"], fontweight="bold", pad=12)
            ax.set_xlabel("Altitud $h$ [$\\mathrm{m}$]", fontsize=STYLE["f_label"])
            ax.set_ylabel("Densidad del aire $\\rho$ [$\\mathrm{kg/m^3}$]", fontsize=STYLE["f_label"])
            ax.legend(loc="upper right", fontsize=STYLE["f_leg"])
            _info_box(ax, 0.03, 0.34, f"Resultados numéricos\n• Altitud $h$: {h_val:.1f} $\\mathrm{{m}}$\n• Densidad $\\rho(h)$: {rho_q:.6f} $\\mathrm{{kg/m^3}}$", STYLE["orange"], STYLE["orange_bg"])

        elif sec == 4:
            vx, vy, speed = physics.componentes_velocidad()
            ax.plot(T_TEL, vx, "o--", color=STYLE["blue"], linewidth=2.0, markersize=6, label="$V_x(t)$ [$\\mathrm{m/s}$]")
            ax.plot(T_TEL, vy, "s--", color=STYLE["orange"], linewidth=2.0, markersize=6, label="$V_y(t)$ [$\\mathrm{m/s}$]")
            ax.plot(T_TEL, speed, "d-", color=STYLE["green"], linewidth=2.6, markersize=6.5, label="$|V(t)| = \\sqrt{V_x(t)^2 + V_y(t)^2}$ [$\\mathrm{m/s}$]")
            ax.axhline(0.0, color="black", linewidth=0.9, linestyle=":")
            ax.set_title("Apartado 4. Cinemática a partir de telemetría (Derivación numérica)", fontsize=STYLE["f_title"], fontweight="bold", pad=12)
            ax.set_xlabel("Tiempo $t$ [$\\mathrm{s}$]", fontsize=STYLE["f_label"])
            ax.set_ylabel("Velocidad [$\\mathrm{m/s}$]", fontsize=STYLE["f_label"])
            ax.legend(loc="upper right", fontsize=STYLE["f_leg"])
            _info_box(ax, 0.03, 0.36, "Resultados numéricos\n• $V_x(t)$: derivación numérica de $x(t)$ respecto a $t$\n• $V_y(t)$: derivación numérica de $y(t)$ respecto a $t$\n• Módulo $|V(t)| = \\sqrt{V_x(t)^2 + V_y(t)^2}$ en función de $t$", STYLE["blue"], "#f4f8ff")

        elif sec == 5:
            cda, rho_ap, (_, _, speed) = float(physics.calcular_parametro_CDA()), float(physics.densidad_aire_apogeo()), physics.componentes_velocidad()
            p_kw = 0.5 * cda * rho_ap * (speed ** 3) / 1000.0
            w_np = float(physics.Numpy_integration(0.5 * cda * rho_ap * (speed ** 3), T_TEL))
            ax.plot(T_TEL, p_kw, "o-", color=STYLE["purple"], linewidth=2.5, markersize=6.5, label="Potencia disipada $P_D(t)$ [$\\mathrm{kW}$]")
            ax.fill_between(T_TEL, 0.0, p_kw, color=STYLE["purple"], alpha=0.25, label=f"Trabajo $W_{{drag}} = {w_np / 1e3:.2f}\\ \\mathrm{{kJ}}$")
            ax.set_title("Apartado 5. Energía disipada por la atmósfera (Integración numérica)", fontsize=STYLE["f_title"], fontweight="bold", pad=12)
            ax.set_xlabel("Tiempo $t$ [$\\mathrm{s}$]", fontsize=STYLE["f_label"])
            ax.set_ylabel("Potencia aerodinámica disipada $P_D$ [$\\mathrm{kW}$]", fontsize=STYLE["f_label"])
            ax.legend(loc="upper right", fontsize=STYLE["f_leg"])
            _info_box(ax, 0.32, 0.72, f"Resultados numéricos\n• Trabajo disipado (NumPy): {w_np:.2f} $\\mathrm{{J}}$ ({w_np / 1e3:.2f} kJ)", STYLE["purple"], "#f9f2ff")

        elif sec == 6:
            t_cur = np.linspace(5.0, 25.0, 300)
            t_imp, _, _ = physics.biseccion(lambda t: physics.altitud(t, v=state["v"]), a=5.0, b=30.0)
            t_imp = float(t_imp)
            ax.plot(T_TEL, Y_TEL, "o--", color=STYLE["blue"], linewidth=2.0, alpha=0.8, label="Telemetría $y_{tel}(t)$")
            ax.plot(t_cur, physics.altitud(t_cur, v=state["v"]), "-", color=STYLE["red"], linewidth=2.6, label=f"Altitud $y(t)$ ($v = {state['v']:.1f}\\ \\mathrm{{m/s}}$)")
            ax.axhline(0.0, color="black", linewidth=1.1)
            ax.scatter([t_imp], [0.0], color=STYLE["red"], s=160, zorder=6, marker="X", label=f"Bisección: $t = {t_imp:.4f}\\ \\mathrm{{s}}$")
            ax.axvline(t_imp, color=STYLE["red"], linestyle=":", linewidth=1.5, alpha=0.85)
            ax.set_title("Apartado 6. Predicción del impacto (Búsqueda de raíces)", fontsize=STYLE["f_title"], fontweight="bold", pad=12)
            ax.set_xlabel("Tiempo $t$ [$\\mathrm{s}$]", fontsize=STYLE["f_label"])
            ax.set_ylabel("Altitud $y(t)$ [$\\mathrm{m}$]", fontsize=STYLE["f_label"])
            ax.legend(loc="upper right", fontsize=STYLE["f_leg"])
            _info_box(ax, 0.03, 0.34, f"Resultados numéricos\n• Instante de impacto (Bisección): {t_imp:.6f} $\\mathrm{{s}}$", STYLE["red"], "#fde8e8")

        fig.canvas.draw_idle()

    btn_specs = [
        (1, "1. Calibración de la plataforma de lanzamiento"),
        (2, "2. Caracterización aerodinámica"),
        (3, "3. Modelo atmosférico local"),
        (4, "4. Cinemática a partir de telemetría"),
        (5, "5. Energía disipada por la atmósfera"),
        (6, "6. Predicción del impacto"),
    ]
    buttons = []
    for idx, (sec_num, lbl) in enumerate(btn_specs):
        btn = Button(plt.axes([0.02, 0.78 - idx * 0.125, 0.27, 0.105]), lbl, color="#e6eef8", hovercolor="#b8d4f2")
        btn.label.set_fontsize(STYLE["f_btn"])
        btn.label.set_fontweight("bold")
        btn.label.set_wrap(True)
        btn.on_clicked(lambda _, s=sec_num: (state.update({"sec": s}), draw()))
        buttons.append(btn)

    slider_h.on_changed(lambda val: (state.update({"h": float(val)}), draw() if state["sec"] == 3 else None))
    fig._ui_refs = (buttons, slider_h)
    draw()
    plt.show()


if __name__ == "__main__":
    dashboard_gui()