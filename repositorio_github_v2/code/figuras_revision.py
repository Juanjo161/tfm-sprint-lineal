# -*- coding: utf-8 -*-
"""Figuras de la revisión de alcance: diagrama PRISMA-ScR y mapa de la evidencia."""
import os, pandas as pd, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import seaborn as sns
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGS = os.path.join(BASE, "figs"); os.makedirs(FIGS, exist_ok=True)
sns.set_theme(style="whitegrid", context="paper", font_scale=1.05)

# ---------- 1. Diagrama de flujo PRISMA-ScR ----------
fig, ax = plt.subplots(figsize=(8.5, 10.5)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(-0.3, 12.6)
def caja(x, y, w, h, txt, c="#deebf7", fs=8.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", fc=c, ec="#3182bd", lw=1.2))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs)
def flecha(x1, y1, x2, y2): ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", lw=1.5, color="k"), zorder=10)
for y, t in [(11.2, "Identificación"), (7.0, "Cribado"), (3.2, "Elegibilidad"), (0.6, "Incluidos")]:
    ax.text(0.15, y, t, rotation=90, fontsize=10, weight="bold", va="center")
caja(0.8, 10.5, 4.4, 1.5, "Registros identificados (14-15/12/2026)\nPubMed n = 170 · Scopus n = 233\nWeb of Science n = 180\nSPORTDiscus with Full Text n = 136\n(total 719)")
caja(5.9, 10.4, 3.8, 1.7, "Eliminados antes del cribado: n = 480\n· Duplicados: n = 454\n· Fuera de 2010-2026 (Scopus): n = 18\n· No recuperables (WoS): n = 8", "#f0f0f0")
caja(0.8, 8.3, 4.4, 1.1, "Registros únicos cribados por\ntítulo y resumen  n = 239")
caja(5.9, 8.15, 3.8, 1.45, "Excluidos en el cribado: n = 153\n(entrenamiento crónico, ayudas\nergogénicas/calentamiento, otra\nmodalidad o población, revisiones)", "#fee0d2")
caja(0.8, 6.1, 4.4, 1.1, "Evaluados para elegibilidad\n(resumen y criterios)  n = 86")
caja(5.9, 5.0, 3.8, 2.6, "Excluidos: n = 24\n· Menores / categorías inferiores: 11\n· Resultado no es sprint lineal: 6\n· Cicloergómetro / tapiz: 2\n· Población o datos no descritos: 2\n· Entrenamiento crónico: 1\n· Resumen de congreso: 1\n· No es un estudio primario: 1", "#fee0d2", 8.2)
caja(0.8, 3.6, 4.4, 1.1, "Buscados a texto completo\nn = 62")
caja(5.9, 2.6, 3.8, 1.9, "Texto completo no disponible: n = 19\n(ni en PubMed Central ni en SPORTDiscus\nwith Full Text ni en acceso abierto;\nno se consulta la web de cada revista)", "#fee0d2", 8.2)
caja(0.8, 1.9, 4.4, 1.0, "Leídos a texto completo  n = 43", fs=8.6)
caja(5.9, 0.9, 3.8, 1.2, "Excluidos tras la lectura: n = 1\n(muestra mayoritariamente menor\nde edad)", "#fee0d2", 8.2)
caja(0.8, 0.0, 4.4, 1.2, "Estudios incluidos en la síntesis\nn = 42\n(A: 22 · B: 14 · C: 6)", "#c7e9c0")
flecha(3.0, 10.5, 3.0, 9.4); flecha(3.0, 8.3, 3.0, 7.2); flecha(3.0, 6.1, 3.0, 4.7); flecha(3.0, 3.6, 3.0, 2.9); flecha(3.0, 1.9, 3.0, 1.2)
flecha(5.2, 11.25, 5.9, 11.25); flecha(5.2, 8.85, 5.9, 8.85); flecha(5.2, 6.4, 5.9, 6.3); flecha(5.2, 4.1, 5.9, 3.7); flecha(5.2, 2.4, 5.9, 1.5)
ax.set_title("Diagrama de flujo PRISMA-ScR del proceso de selección", fontsize=12)
fig.tight_layout(); fig.savefig(os.path.join(FIGS, "fig01_prisma.png"), dpi=200); plt.close(fig)

# ---------- 2. Mapa de la evidencia ----------
d = pd.read_csv(os.path.join(BASE, "data", "tabla_extraccion.csv"))
d["anio"] = d.cita.str.extract(r"\((\d{4})").astype(int)
cat = {"A": "A. Perfil (entre atletas)", "B": "B. Estado diario / contexto", "C": "C. Individualización / ML"}
d["cat"] = d.categoria.map(cat)
fig, axs = plt.subplots(2, 2, figsize=(11, 8))
# a) por periodo y categoría
d["periodo"] = pd.cut(d.anio, [2009, 2015, 2020, 2023, 2026], labels=["2010-15", "2016-20", "2021-23", "2024-26"])
ct = pd.crosstab(d.periodo, d.cat)
ct.plot(kind="bar", stacked=True, ax=axs[0, 0], color=["#6baed6", "#fd8d3c", "#74c476"], rot=0)
axs[0, 0].set(title="a) Estudios por periodo y categoría", xlabel="", ylabel="Nº de estudios"); axs[0, 0].legend(fontsize=8, loc="upper left", framealpha=1); axs[0, 0].set_ylim(0, 18)
# b) nivel / amateur
lv = d.amateur.map({"Sí": "Amateur / recreativo", "Parcial": "Muestra mixta", "No": "Competición / élite / profesional"}).value_counts()
axs[0, 1].barh(lv.index, lv.values, color=["#9e9ac8", "#bcbddc", "#54278f"][:len(lv)])
for i, v in enumerate(lv.values): axs[0, 1].text(v + 0.3, i, str(v), va="center")
axs[0, 1].set(title="b) Nivel de los participantes", xlabel="Nº de estudios")
# c) grupos de factores
grupos = {
    "Perfil F-V / potencia": r"F-V|Pmax|potencia|Potencia|F0",
    "Fuerza / salto": r"CMJ|salto|1RM|IMTP|RSI|fuerza",
    "Técnica / cinemática": r"cinem|Cinem|técnic|paso|orientación|EMG|espaciotempor|zancada|biomec",
    "Antropometría / músculo / sexo / edad": r"Sexo|sexo|Edad|edad|masa|muscular|Volúmenes|grasa|Composición",
    "Nivel / deporte / posición": r"Nivel|nivel|posición|Deporte|deporte|especialidad|Especialidad|Código",
    "Carga / fatiga / recuperación": r"[Cc]arga|[Ff]atiga|sesión|Sesiones|Lesión|lesión|temporada|Tiempo desde",
    "HRV / bienestar / sueño / hormonas": r"HRV|PRS|recuperación percibida|Testosterona|[Ss]ueño|bienestar|Estado de 19",
    "Ciclo menstrual / ambiente / calzado": r"menstrual|Calor|calor|[Vv]iento|Calzado|Rigidez",
    "Biomarcadores / otros": r"Metabol|aeróbica",
}
M = pd.DataFrame({g: d.factores.str.contains(p, regex=True) for g, p in grupos.items()})
M["cat"] = d.cat
hm = M.groupby("cat").sum().T
sns.heatmap(hm, annot=True, fmt="d", cmap="YlGnBu", cbar=False, ax=axs[1, 0])
axs[1, 0].set(title="c) Factores estudiados (un estudio puede\ntener varios)", xlabel="", ylabel="")
axs[1, 0].set_xticklabels([c.split(". ")[0] for c in hm.columns], rotation=0)
# d) análisis
an = pd.Series({
    "Correlación / comparación de grupos": int((~d.analisis.str.contains("mixto|ML|aprendizaje|Random|PCA|elastic|clúster|ARIMA|refuerzo|regresión múltiple|Regresión múltiple|regresión por pasos", case=False)).sum()),
    "Regresión múltiple": int(d.analisis.str.contains("regresión múltiple|regresión por pasos|Regresión múltiple", case=False).sum()),
    "Modelos (lineales) mixtos": int((d.modelo_mixto == "Sí").sum()),
    "Aprendizaje automático / clúster": int((d.ml == "Sí").sum()),
    "Diseño intraindividual / N-of-1": int(d.diseno.str.contains("intra|N-of-1|Intraindividual|caso", case=False).sum()),
})
axs[1, 1].barh(an.index, an.values, color="#41ab5d")
for i, v in enumerate(an.values): axs[1, 1].text(v + 0.3, i, str(v), va="center")
axs[1, 1].set(title="d) Enfoque de análisis (no excluyentes)", xlabel="Nº de estudios")
fig.suptitle("Mapa de la evidencia (n = 42 estudios incluidos)", fontsize=13)
fig.tight_layout(); fig.savefig(os.path.join(FIGS, "fig02_mapa_evidencia.png"), dpi=200); plt.close(fig)
print(an.to_dict()); print(hm); print(lv.to_dict()); print(ct)
