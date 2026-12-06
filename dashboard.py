import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch
from matplotlib.widgets import Button, Slider
import numpy as np
import physics
import maths

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Lexend", "DejaVu Sans", "Arial", "sans-serif"]

STYLE = {
    "figsize": (14.5, 8.8),
    "margins": {"left": 0.38, "right": 0.95, "top": 0.87, "bottom": 0.21},
    "f_title": 18,
    "f_label": 15.5,
    "f_tick": 13.5,
    "f_leg": 13,
    "f_info": 13.5,
    "f_btn": 12.5,
    "f_sld": 13.5,
    "bg_screen": "#171717",
    "bg_panel": "#373738",
    "fg_text": "#f5f2f3",
    "ax_long": "#6cf57c",
    "ax_horiz": "#ff8e6b",
    "ax_vert": "#5ad5e8",
    "reg_line": "#f5ff36",
    "tunnel_pts": "#f5f2f3",
    "interp_line": "#79e4f7",
    "star_alt": "#faa92f",
    "isa_pts": "#f2efeb",
    "vx_col": "#83d6f7",
    "vy_col": "#fcc33d",
    "v_mod_col": "#87f783",
    "sec5_col": "#d679f7",
    "tel_col": "#a1fff4",
    "imp_col": "#fc86a1",
}

Q_TUNEL = np.array([500, 1000, 1500, 2000, 2500, 3000], dtype=float)
F_DRAG_TUNEL = np.array([12.1, 25.3, 37.8, 51.0, 62.5, 76.2], dtype=float)
ALT_ISA = np.array([0, 500, 1000, 1500, 2000, 2500], dtype=float)
RHO_ISA = np.array([1.225, 1.167, 1.112, 1.058, 1.007, 0.957], dtype=float)
T_TEL = np.linspace(0, 8, 17)
Y_TEL = np.array([0, 85, 160, 225, 280, 325, 360, 385, 400, 405, 400, 385, 360, 325, 280, 225, 160], dtype=float)

V_DEFAULT_AP6 = 35.0


def _info_box(ax, x, y, text, edge=None, bg=None):
    edge = STYLE["fg_text"] if edge is None else edge
    bg = STYLE["bg_panel"] if bg is None else bg
    ax.text(
        x,
        y,
        text,
        transform=ax.transAxes,
        fontsize=STYLE["f_info"],
        fontfamily="Lexend",
        color=STYLE["fg_text"],
        va="top",
        bbox={
            "boxstyle": "round,pad=0.55",
            "facecolor": bg,
            "edgecolor": edge,
            "linewidth": 1.3,
            "alpha": 0.95,
        },
    )


def _style_axes(ax):
    ax.set_facecolor(STYLE["bg_panel"])
    ax.tick_params(axis="both", colors=STYLE["fg_text"], labelsize=STYLE["f_tick"])
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_fontfamily("Lexend")
    ax.xaxis.label.set_color(STYLE["fg_text"])
    ax.xaxis.label.set_fontfamily("Lexend")
    ax.yaxis.label.set_color(STYLE["fg_text"])
    ax.yaxis.label.set_fontfamily("Lexend")
    ax.title.set_color(STYLE["fg_text"])
    ax.title.set_fontfamily("Lexend")
    for spine in ax.spines.values():
        spine.set_color(STYLE["fg_text"])
        spine.set_linewidth(1.1)
    ax.grid(True, linestyle="--", alpha=0.35, color=STYLE["fg_text"])


def _style_legend(ax, loc="upper left"):
    leg = ax.legend(
        loc=loc,
        fontsize=STYLE["f_leg"],
        facecolor=STYLE["bg_panel"],
        edgecolor=STYLE["fg_text"],
        framealpha=0.95,
    )
    for txt in leg.get_texts():
        txt.set_color(STYLE["fg_text"])
        txt.set_fontfamily("Lexend")
    return leg


def _formatear_componentes_tiempo(t_arr, vx, vy, speed):
    vx = np.asarray(vx, dtype=float)
    vy = np.asarray(vy, dtype=float)
    speed = np.asarray(speed, dtype=float)
    indices_clave = sorted({0, len(t_arr) // 2, len(t_arr) - 1})
    lineas_t = [
        f"  t={t_arr[i]:.1f}s: Vx={vx[i]:.2f}, Vy={vy[i]:.2f}, |V|={speed[i]:.2f} m/s"
        for i in indices_clave
    ]
    return (
        "Resultados numéricos en función de t\n"
        + "\n".join(lineas_t)
        + f"\n• |V| mín/máx: {speed.min():.2f} / {speed.max():.2f} m/s"
    )


def dashboard_gui(results=None):
    m = STYLE["margins"]
    fig, ax = plt.subplots(figsize=STYLE["figsize"], facecolor=STYLE["bg_screen"])
    fig.canvas.manager.set_window_title("Análisis de Trayectoria Balística con resistencia aerodinámica")
    plt.subplots_adjust(left=m["left"], right=m["right"], top=m["top"], bottom=m["bottom"])

    v_default = V_DEFAULT_AP6
    state = {"sec": 1, "h": 405.0, "v": v_default}

    ax_h = plt.axes([0.45, 0.055, 0.47, 0.035], facecolor=STYLE["bg_panel"])
    slider_h = Slider(
        ax_h,
        "Altitud h [m]",
        0.0,
        2500.0,
        valinit=state["h"],
        valstep=5.0,
        color=STYLE["star_alt"],
    )
    slider_h.label.set_fontsize(STYLE["f_sld"])
    slider_h.label.set_fontweight("bold")
    slider_h.label.set_fontfamily("Lexend")
    slider_h.label.set_color(STYLE["fg_text"])
    slider_h.valtext.set_fontsize(STYLE["f_sld"])
    slider_h.valtext.set_fontfamily("Lexend")
    slider_h.valtext.set_color(STYLE["fg_text"])
    for spine in ax_h.spines.values():
        spine.set_color(STYLE["fg_text"])

    v_max = max(100.0, round(v_default * 2.0, 1))
    ax_v = plt.axes([0.45, 0.055, 0.47, 0.035], facecolor=STYLE["bg_panel"])
    slider_v = Slider(
        ax_v,
        "Velocidad inicial v [m/s]",
        0.0,
        v_max,
        valinit=state["v"],
        valstep=0.5,
        color=STYLE["imp_col"],
    )
    slider_v.label.set_fontsize(STYLE["f_sld"])
    slider_v.label.set_fontweight("bold")
    slider_v.label.set_fontfamily("Lexend")
    slider_v.label.set_color(STYLE["fg_text"])
    slider_v.valtext.set_fontsize(STYLE["f_sld"])
    slider_v.valtext.set_fontfamily("Lexend")
    slider_v.valtext.set_color(STYLE["fg_text"])
    for spine in ax_v.spines.values():
        spine.set_color(STYLE["fg_text"])

    def draw():
        ax.clear()
        sec, h_val = state["sec"], state["h"]
        ax_h.set_visible(sec == 3)
        ax_v.set_visible(sec == 6)
        _style_axes(ax)

        if sec == 1:
            a = physics.resolver_acelerometro()
            bar_colors = [STYLE["ax_long"], STYLE["ax_horiz"], STYLE["ax_vert"]]
            bars = ax.bar(
                ["Componente longitudinal ($a_x$)", "Componente horizontal ($a_y$)", "Componente vertical ($a_z$)"],
                a,
                color=bar_colors,
                edgecolor=STYLE["fg_text"],
                linewidth=1.1,
                width=0.45,
            )
            ax.axhline(0.0, color=STYLE["fg_text"], linewidth=0.9)
            ax.set_title(
                "Apartado 1. Calibración de la plataforma de lanzamiento (Sistema lineal)",
                fontsize=STYLE["f_title"],
                fontweight="bold",
                pad=12,
            )
            ax.set_xlabel("Componentes del acelerómetro", fontsize=STYLE["f_label"])
            ax.set_ylabel("Aceleración [$\\mathrm{m/s^2}$]", fontsize=STYLE["f_label"])
            ax.set_ylim(-28.0, 135.0)
            ax.legend(
                handles=[
                    Patch(facecolor=STYLE["ax_long"], edgecolor=STYLE["fg_text"], label="Longitudinal ($a_x$)"),
                    Patch(facecolor=STYLE["ax_horiz"], edgecolor=STYLE["fg_text"], label="Horizontal ($a_y$)"),
                    Patch(facecolor=STYLE["ax_vert"], edgecolor=STYLE["fg_text"], label="Vertical ($a_z$)"),
                ],
                loc="upper left",
                fontsize=STYLE["f_leg"],
                facecolor=STYLE["bg_panel"],
                edgecolor=STYLE["fg_text"],
                framealpha=0.95,
            )
            for txt in ax.get_legend().get_texts():
                txt.set_color(STYLE["fg_text"])
                txt.set_fontfamily("Lexend")
            for b, val in zip(bars, a):
                ax.text(
                    b.get_x() + b.get_width() / 2.0,
                    val + (3.5 if val >= 0 else -13.0),
                    f"{val:.2f} $\\mathrm{{m/s^2}}$",
                    ha="center",
                    va="bottom",
                    fontsize=STYLE["f_tick"],
                    fontfamily="Lexend",
                    fontweight="bold",
                    color=STYLE["fg_text"],
                )
            _info_box(
                ax,
                0.03,
                0.62,
                f"Resultados numéricos\n• Longitudinal ($a_x$): {a[0]:.4f} $\\mathrm{{m/s^2}}$\n• Horizontal ($a_y$): {a[1]:.4f} $\\mathrm{{m/s^2}}$\n• Vertical ($a_z$): {a[2]:.4f} $\\mathrm{{m/s^2}}$\n• Módulo $|\\vec{{a}}|$: {np.linalg.norm(a):.4f} $\\mathrm{{m/s^2}}$",
            )

        elif sec == 2:
            cda = float(physics.calcular_parametro_CDA())
            _, b_lin = np.polyfit(Q_TUNEL, F_DRAG_TUNEL, deg=1)
            q_fine = np.linspace(Q_TUNEL.min(), Q_TUNEL.max(), 200)
            ax.scatter(
                Q_TUNEL,
                F_DRAG_TUNEL,
                color=STYLE["tunnel_pts"],
                edgecolor=STYLE["fg_text"],
                linewidth=0.8,
                s=85,
                zorder=5,
                label="Datos del túnel de viento",
            )
            ax.plot(
                q_fine,
                cda * q_fine,
                color=STYLE["reg_line"],
                linewidth=2.5,
                label="Regresión lineal $F_D = C_D A \\cdot q + b$",
            )
            ax.set_title(
                "Apartado 2. Caracterización aerodinámica (Regresión lineal)",
                fontsize=STYLE["f_title"],
                fontweight="bold",
                pad=12,
            )
            ax.set_xlabel("Presión dinámica $q$ [$\\mathrm{Pa}$]", fontsize=STYLE["f_label"])
            ax.set_ylabel("Fuerza de resistencia $F_D$ [$\\mathrm{N}$]", fontsize=STYLE["f_label"])
            _style_legend(ax, loc="upper left")
            _info_box(
                ax,
                0.03,
                0.70,
                f"Resultados numéricos\n• Coeficiente $C_D A$ (pendiente): {cda:.6f} $\\mathrm{{m^2}}$\n• Ordenada en el origen ($b$): {b_lin:.4f} $\\mathrm{{N}}$",
            )

        elif sec == 3:
            h_fine = np.linspace(ALT_ISA.min(), ALT_ISA.max(), 200)
            rho_q = float(physics.interpolacion_numpy(ALT_ISA, RHO_ISA, h_val))
            ax.plot(
                h_fine,
                physics.interpolacion_numpy(ALT_ISA, RHO_ISA, h_fine),
                color=STYLE["interp_line"],
                linewidth=2.5,
                label="Curva interpolada $\\rho(h)$",
            )
            ax.scatter(
                ALT_ISA,
                RHO_ISA,
                color=STYLE["isa_pts"],
                edgecolor=STYLE["bg_screen"],
                linewidth=0.8,
                s=70,
                zorder=5,
                label="Nodos ISA",
            )
            ax.scatter(
                [h_val],
                [rho_q],
                color=STYLE["star_alt"],
                s=180,
                marker="*",
                zorder=6,
                label=f"Altitud $h = {h_val:.0f}\\ \\mathrm{{m}}$",
            )
            ax.axvline(h_val, color=STYLE["star_alt"], linestyle=":", linewidth=1.5, alpha=0.9)
            ax.axhline(rho_q, color=STYLE["star_alt"], linestyle=":", linewidth=1.5, alpha=0.9)
            ax.set_title(
                "Apartado 3. Modelo atmosférico local (Interpolación 1D)",
                fontsize=STYLE["f_title"],
                fontweight="bold",
                pad=12,
            )
            ax.set_xlabel("Altitud $h$ [$\\mathrm{m}$]", fontsize=STYLE["f_label"])
            ax.set_ylabel("Densidad del aire $\\rho$ [$\\mathrm{kg/m^3}$]", fontsize=STYLE["f_label"])
            _style_legend(ax, loc="upper right")
            _info_box(
                ax,
                0.03,
                0.35,
                f"Resultados numéricos\n• Altitud $h$: {h_val:.1f} $\\mathrm{{m}}$\n• Densidad $\\rho(h)$: {rho_q:.6f} $\\mathrm{{kg/m^3}}$",
            )

        elif sec == 4:
            vx, vy, speed = physics.componentes_velocidad()
            ax.plot(
                T_TEL,
                vx,
                "o--",
                color=STYLE["vx_col"],
                linewidth=2.0,
                markersize=6,
                label="$V_x(t)$ [$\\mathrm{m/s}$]",
            )
            ax.plot(
                T_TEL,
                vy,
                "s--",
                color=STYLE["vy_col"],
                linewidth=2.0,
                markersize=6,
                label="$V_y(t)$ [$\\mathrm{m/s}$]",
            )
            ax.plot(
                T_TEL,
                speed,
                "d-",
                color=STYLE["v_mod_col"],
                linewidth=2.6,
                markersize=6.5,
                label="$|V(t)| = \\sqrt{V_x(t)^2 + V_y(t)^2}$ [$\\mathrm{m/s}$]",
            )
            ax.axhline(0.0, color=STYLE["fg_text"], linewidth=0.9, linestyle=":")
            ax.set_title(
                "Apartado 4. Cinemática a partir de telemetría (Derivación numérica)",
                fontsize=STYLE["f_title"],
                fontweight="bold",
                pad=12,
            )
            ax.set_xlabel("Tiempo $t$ [$\\mathrm{s}$]", fontsize=STYLE["f_label"])
            ax.set_ylabel("Velocidad [$\\mathrm{m/s}$]", fontsize=STYLE["f_label"])
            _style_legend(ax, loc="upper right")
            _info_box(
                ax,
                0.03,
                0.42,
                _formatear_componentes_tiempo(T_TEL, vx, vy, speed),
            )

        elif sec == 5:
            cda, rho_ap, (_, _, speed) = (
                float(physics.calcular_parametro_CDA()),
                float(physics.densidad_aire_apogeo()),
                physics.componentes_velocidad(),
            )
            p_kw = 0.5 * cda * rho_ap * (speed ** 3) / 1000.0
            w_np = float(physics.Numpy_integration(0.5 * cda * rho_ap * (speed ** 3), T_TEL))
            ax.plot(
                T_TEL,
                p_kw,
                "o-",
                color=STYLE["sec5_col"],
                linewidth=2.5,
                markersize=6.5,
                label="Potencia disipada $P_D(t)$ [$\\mathrm{kW}$]",
            )
            ax.fill_between(
                T_TEL,
                0.0,
                p_kw,
                color=STYLE["sec5_col"],
                alpha=0.25,
                label=f"Trabajo $W_{{drag}} = {w_np / 1e3:.2f}\\ \\mathrm{{kJ}}$",
            )
            ax.set_title(
                "Apartado 5. Energía disipada por la atmósfera (Integración numérica)",
                fontsize=STYLE["f_title"],
                fontweight="bold",
                pad=12,
            )
            ax.set_xlabel("Tiempo $t$ [$\\mathrm{s}$]", fontsize=STYLE["f_label"])
            ax.set_ylabel("Potencia aerodinámica disipada $P_D$ [$\\mathrm{kW}$]", fontsize=STYLE["f_label"])
            _style_legend(ax, loc="upper right")
            _info_box(
                ax,
                0.30,
                0.70,
                f"Resultados numéricos\n• Trabajo disipado (NumPy): {w_np:.2f} $\\mathrm{{J}}$ ({w_np / 1e3:.2f} kJ)",
            )

        elif sec == 6:
            v_cur = state["v"]
            f = lambda t: physics.altitud(t, v=v_cur)
            df = lambda t: physics.derivada_altitud(t, v=v_cur)
            t_imp, _, _ = physics.newton_raphson(f, df, x0=15.0)
            t_imp = float(t_imp)
            t_cur = np.linspace(0.0, max(25.0, t_imp * 1.2), 300)
            ax.plot(
                t_cur,
                physics.altitud(t_cur, v=v_cur),
                "-",
                color=STYLE["imp_col"],
                linewidth=2.6,
                label=f"Altitud $y(t)$ ($v = {v_cur:.1f}\\ \\mathrm{{m/s}}$)",
            )
            ax.axhline(0.0, color=STYLE["fg_text"], linewidth=1.1)
            ax.scatter(
                [t_imp],
                [0.0],
                color=STYLE["imp_col"],
                s=160,
                zorder=6,
                marker="X",
                label=f"Newton-Raphson: $t = {t_imp:.4f}\\ \\mathrm{{s}}$",
            )
            ax.axvline(t_imp, color=STYLE["imp_col"], linestyle=":", linewidth=1.5, alpha=0.85)
            ax.set_title(
                "Apartado 6. Predicción del impacto (Búsqueda de raíces)",
                fontsize=STYLE["f_title"],
                fontweight="bold",
                pad=12,
            )
            ax.set_xlabel("Tiempo $t$ [$\\mathrm{s}$]", fontsize=STYLE["f_label"])
            ax.set_ylabel("Altitud $y(t)$ [$\\mathrm{m}$]", fontsize=STYLE["f_label"])
            _style_legend(ax, loc="upper right")
            _info_box(
                ax,
                0.03,
                0.35,
                f"Resultados numéricos\n• Velocidad inicial $v$: {v_cur:.2f} $\\mathrm{{m/s}}$\n• Instante de impacto (Newton-Raphson): {t_imp:.6f} $\\mathrm{{s}}$",
            )

        fig.canvas.draw_idle()

    btn_specs = [
        (1, "1. Plataforma de lanzamiento"),
        (2, "2. Caracterización aerodinámica"),
        (3, "3. Modelo atmosférico local"),
        (4, "4. Cinemática a partir de telemetría"),
        (5, "5. Energía disipada por la atmósfera"),
        (6, "6. Predicción del impacto"),
    ]
    buttons = []
    rounded_patches = []

    for idx, (sec_num, lbl) in enumerate(btn_specs):
        btn_ax = plt.axes([0.02, 0.78 - idx * 0.125, 0.27, 0.105])
        btn_ax.set_facecolor(STYLE["bg_screen"])
        btn_ax.patch.set_visible(False)
        for spine in btn_ax.spines.values():
            spine.set_visible(False)

        round_box = FancyBboxPatch(
            (0.03, 0.06),
            0.94,
            0.88,
            boxstyle="round,pad=0.01,rounding_size=0.14",
            transform=btn_ax.transAxes,
            facecolor=STYLE["bg_panel"],
            edgecolor=STYLE["fg_text"],
            linewidth=1.5,
            zorder=0,
        )
        btn_ax.add_patch(round_box)
        rounded_patches.append(round_box)

        btn = Button(btn_ax, lbl, color=STYLE["bg_panel"], hovercolor="#4a4a4c")
        btn.ax.patch.set_visible(False)
        btn.label.set_fontsize(STYLE["f_btn"])
        btn.label.set_fontfamily("Lexend")
        btn.label.set_fontweight("bold")
        btn.label.set_color(STYLE["fg_text"])
        btn.label.set_wrap(True)
        btn.label.set_zorder(2)
        btn.on_clicked(lambda _, s=sec_num: (state.update({"sec": s}), draw()))
        buttons.append(btn)

    slider_h.on_changed(lambda val: (state.update({"h": float(val)}), draw() if state["sec"] == 3 else None))
    slider_v.on_changed(lambda val: (state.update({"v": float(val)}), draw() if state["sec"] == 6 else None))
    fig._ui_refs = (buttons, slider_h, slider_v, rounded_patches)
    draw()
    plt.show()


if __name__ == "__main__":
    dashboard_gui()