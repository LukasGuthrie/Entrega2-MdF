# -*- coding: utf-8 -*-
"""
Procesamiento de datos ADV - Entrega 2 (ICH1104, Grupo 1).
Lee las series crudas de ./grupo1, aplica el filtro de correlacion y el
despiking de Goring & Nikora, y genera las tres figuras del informe.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DIR_DATOS  = Path(__file__).resolve().parent / "grupo1"
DIR_SALIDA = Path(__file__).resolve().parent

CORR_MIN = 70.0     # umbral del filtro de correlacion [%]
RET_CONF = 50.0     # retencion minima para considerar una altura confiable [%]
FS       = 40.0     # frecuencia de muestreo [Hz]
U_REF    = 6.0      # velocidad de referencia del perfil confiable [cm/s]

NAVY, ACCENT, GREY = "#1B3A5B", "#B5402E", "#555B66"

# Cada altura medida: (n de medicion, archivo, altura y sobre el fondo [cm])
MEDICIONES = [
    (1, "grupo1 med1.csv",    7.52),
    (2, "grupo1 med2.csv",    8.00),
    (3, "grupo1 med3.csv",    8.56),
    (4, "grupo 1 med 4.csv",  9.03),
    (5, "grupo1 med5.csv",    9.57),
    (6, "grupo 1 med 6.csv", 10.54),
    (7, "grupo1 med7.csv",   11.53),
    (8, "grupo 1 med 8.csv", 13.50),
    (9, "grupo1 med9.csv",   15.50),
]

COL_V1, COL_V2, COL_V3 = "V1/X/E(cm/s)", "V2/Y/N(cm/s)", "V3/Z/U(cm/s)"
COL_C1, COL_C2, COL_C3 = "Corr1(%)", "Corr2(%)", "Corr3(%)"


def despike_goring_nikora(x, max_iter=20):
    """Marca los spikes de una serie por umbral en el espacio de fases.

    Se comparan la serie y sus dos primeras derivadas contra un elipsoide de
    semiejes lambda*sigma (lambda = sqrt(2 ln N)); los puntos fuera del
    elipsoide son spikes. Se itera interpolando hasta que no aparecen nuevos.
    """
    x = np.asarray(x, dtype=float)
    n = x.size
    spike = np.zeros(n, dtype=bool)
    idx = np.arange(n)
    xw = x.copy()
    lam = np.sqrt(2.0 * np.log(n))

    for _ in range(max_iter):
        f = xw - np.nanmean(xw)
        d1 = np.gradient(f)
        d2 = np.gradient(d1)
        theta = np.arctan2(np.sum(f * d2), np.sum(f * f))
        ct, st = np.cos(theta), np.sin(theta)
        xr = f * ct + d2 * st
        yr = d1
        zr = -f * st + d2 * ct
        a = lam * np.std(xr) or np.inf
        b = lam * np.std(yr) or np.inf
        c = lam * np.std(zr) or np.inf
        fuera = (xr / a) ** 2 + (yr / b) ** 2 + (zr / c) ** 2 > 1.0
        if not (fuera & ~spike).any():
            break
        spike |= fuera
        buenos = np.where(~spike)[0]
        if buenos.size < 2:
            break
        xw = np.interp(idx, buenos, x[buenos])

    return spike


def procesar_medicion(med, archivo, y):
    df = pd.read_csv(DIR_DATOS / archivo, sep="\t")
    V1 = df[COL_V1].to_numpy(float)
    V2 = df[COL_V2].to_numpy(float)
    V3 = df[COL_V3].to_numpy(float)
    C1 = df[COL_C1].to_numpy(float)
    C2 = df[COL_C2].to_numpy(float)
    C3 = df[COL_C3].to_numpy(float)
    n_tot = V1.size

    # (i) filtro de correlacion: >= 70% en los tres haces
    ok_corr = (C1 >= CORR_MIN) & (C2 >= CORR_MIN) & (C3 >= CORR_MIN)
    ret = 100.0 * ok_corr.sum() / n_tot
    V1c, V2c, V3c = V1[ok_corr], V2[ok_corr], V3[ok_corr]

    # (ii) despiking por componente; se descarta la muestra si alguna falla
    spike = (despike_goring_nikora(V1c)
             | despike_goring_nikora(V2c)
             | despike_goring_nikora(V3c))
    valido = ~spike

    # campo medio en convencion de flujo (u = -V1) y estadisticos de 2do orden
    u = -V1c[valido]
    v = V2c[valido]
    w = V3c[valido]
    ub, vb, wb = u.mean(), v.mean(), w.mean()
    su, sv, sw = u.std(ddof=1), v.std(ddof=1), w.std(ddof=1)
    k = 0.5 * (su**2 + sv**2 + sw**2)
    # esfuerzo de Reynolds con el signo reportado en el informe (-<V1' V2'>)
    uv = np.mean((u - ub) * (v - vb))

    return {
        "med": med, "y": y, "ret": ret,
        "u": ub, "v": vb, "w": wb, "su": su, "sv": sv, "sw": sw,
        "k": k, "uv": uv, "confiable": ret >= RET_CONF,
        "u_corr": -V1c, "spike": spike,
    }


def figura_calidad(R, m1):
    fig, (axa, axb) = plt.subplots(1, 2, figsize=(11, 4.2))

    y = np.array([r["y"] for r in R])
    ret = np.array([r["ret"] for r in R])
    conf = np.array([r["confiable"] for r in R])

    axa.plot(ret, y, "-", color=GREY, lw=1.2, zorder=1)
    axa.scatter(ret[conf], y[conf], s=70, facecolor=NAVY, edgecolor=NAVY,
                zorder=3, label="Confiable ($\\geq 50\\%$)")
    axa.scatter(ret[~conf], y[~conf], s=70, facecolor="white", edgecolor=NAVY,
                linewidth=1.4, zorder=3, label="Poco confiable")
    axa.axvline(RET_CONF, ls="--", color=ACCENT, lw=1.3)
    axa.text(RET_CONF + 1.5, y.max(), "umbral 50 %", color=ACCENT,
             fontsize=9, va="top")
    for r in R:
        axa.annotate(f"med {r['med']}", (r["ret"], r["y"]),
                     textcoords="offset points", xytext=(6, -3),
                     fontsize=7.5, color=GREY)
    axa.set_xlabel("Muestras retenidas tras filtro de correlacion [%]")
    axa.set_ylabel("Altura sobre el fondo  $y$ [cm]")
    axa.set_title("(a) Calidad de la senal vs altura", color=NAVY, fontsize=11)
    axa.legend(frameon=False, fontsize=9, loc="lower right")
    axa.grid(alpha=0.25)

    # tramo con mas spikes de med 1 para ilustrar el despiking
    u_corr, spike = m1["u_corr"], m1["spike"]
    win = 1400
    if spike.sum() > 0:
        i0 = int(np.argmax(np.convolve(spike.astype(int), np.ones(win, int), "valid")))
    else:
        i0 = 0
    i1 = min(i0 + win, u_corr.size)
    t = np.arange(i0, i1) / FS
    seg, seg_sp = u_corr[i0:i1], spike[i0:i1]

    axb.plot(t, seg, color=NAVY, lw=0.7, label="Serie filtrada (corr.)")
    axb.scatter(t[seg_sp], seg[seg_sp], s=22, color=ACCENT, zorder=3,
                label="Spikes (Goring & Nikora)")
    axb.set_xlabel("Tiempo  $t$ [s]")
    axb.set_ylabel("Velocidad longitudinal  $u=-V_1$ [cm/s]")
    axb.set_title("(b) Serie temporal de med 1 y spikes detectados",
                  color=NAVY, fontsize=11)
    axb.legend(frameon=False, fontsize=9, loc="upper right")
    axb.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(DIR_SALIDA / "e2_fig1_calidad.pdf", bbox_inches="tight")
    plt.close(fig)


def figura_perfil(R):
    fig, ax = plt.subplots(figsize=(5.2, 6.0))
    y = np.array([r["y"] for r in R])
    u = np.array([r["u"] for r in R])
    conf = np.array([r["confiable"] for r in R])

    ax.plot(u, y, "-", color=GREY, lw=1.2, zorder=1)
    ax.scatter(u[conf], y[conf], s=75, facecolor=NAVY, edgecolor=NAVY,
               zorder=3, label="Confiable")
    ax.scatter(u[~conf], y[~conf], s=75, facecolor="white", edgecolor=NAVY,
               linewidth=1.4, zorder=3, label="Poco confiable")
    ax.axvline(U_REF, ls="--", color=ACCENT, lw=1.3)
    ax.text(U_REF + 0.15, y.max(), f"$u_{{ref}}\\approx {U_REF:.1f}$ cm/s",
            color=ACCENT, fontsize=9.5, va="top")
    ax.axvline(0, color="k", lw=0.8, alpha=0.5)
    ax.set_xlabel("Velocidad media longitudinal  $u=-V_1$ [cm/s]")
    ax.set_ylabel("Altura sobre el fondo  $y$ [cm]")
    ax.set_title("Perfil de velocidad media en la estela\n($x=7$ cm del vehiculo)",
                 color=NAVY, fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(DIR_SALIDA / "e2_fig2_perfil.pdf", bbox_inches="tight")
    plt.close(fig)


def figura_turbulencia(R):
    fig, (axa, axb) = plt.subplots(1, 2, figsize=(10, 6.0), sharey=True)
    y = np.array([r["y"] for r in R])
    k = np.array([r["k"] for r in R])
    uv = np.array([r["uv"] for r in R])
    conf = np.array([r["confiable"] for r in R])

    def perfil(ax, val, xlabel, titulo):
        ax.plot(val, y, "-", color=GREY, lw=1.2, zorder=1)
        ax.scatter(val[conf], y[conf], s=75, facecolor=NAVY, edgecolor=NAVY,
                   zorder=3, label="Confiable")
        ax.scatter(val[~conf], y[~conf], s=75, facecolor="white",
                   edgecolor=NAVY, linewidth=1.4, zorder=3, label="Poco confiable")
        ax.set_xlabel(xlabel)
        ax.set_title(titulo, color=NAVY, fontsize=11)
        ax.grid(alpha=0.25)

    perfil(axa, k, "$k$  [cm$^2$/s$^2$]", "(a) Energia cinetica turbulenta")
    perfil(axb, uv, r"$-\overline{u'v'}$  [cm$^2$/s$^2$]", "(b) Esfuerzo de Reynolds")
    axb.axvline(0, color="k", lw=0.8, alpha=0.5)
    axa.set_ylabel("Altura sobre el fondo  $y$ [cm]")
    axa.legend(frameon=False, fontsize=9, loc="upper right")

    fig.tight_layout()
    fig.savefig(DIR_SALIDA / "e2_fig3_turbulencia.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    plt.rcParams.update({
        "font.size": 10, "axes.titlesize": 11, "axes.edgecolor": GREY,
        "axes.labelcolor": "#202020", "text.color": "#202020",
        "xtick.color": GREY, "ytick.color": GREY, "figure.dpi": 110,
    })
    R = [procesar_medicion(m, a, y) for m, a, y in MEDICIONES]
    figura_calidad(R, R[0])
    figura_perfil(R)
    figura_turbulencia(R)


if __name__ == "__main__":
    main()
