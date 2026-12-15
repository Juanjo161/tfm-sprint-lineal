# -*- coding: utf-8 -*-
"""Genera el documento complementario de bibliografía clasificada (LaTeX) a partir de
referencias.tex, la tabla de extracción y la tabla de texto completo."""
import re, csv, os, unicodedata
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ref_act = open(os.path.join(BASE, "build", "referencias.tex"), encoding="utf-8").read()
ref_old = open(os.path.join(BASE, "bib", "referencias_v2.tex"), encoding="utf-8").read()

def entradas(txt):
    return [e.strip().lstrip("*") for e in txt.split("\n\n") if e.strip() and "\\noindent" not in e]
ACT, OLD = entradas(ref_act), entradas(ref_old)

def norm(x):
    return unicodedata.normalize("NFKD", x).encode("ascii", "ignore").decode().lower()

def busca(lista, apellido, anio):
    c = [e for e in lista if norm(e).startswith(norm(apellido)) and f"({anio}" in e]
    assert len(c) == 1, (apellido, anio, len(c))
    return c[0]

def doi_de(e):
    m = re.search(r"\\url\{(https://doi\.org/[^}]+)\}", e)
    return m.group(1) if m else ""

def limpia(e):
    e = re.sub(r"\s*\\url\{[^}]+\}", "", e).replace("\\par", "").strip()
    return e

tc = {r["id"]: r for r in csv.DictReader(open(os.path.join(BASE, "data", "texto_completo.csv"), encoding="utf-8"))}
ext = list(csv.DictReader(open(os.path.join(BASE, "data", "tabla_extraccion.csv"), encoding="utf-8")))

PARAM = {"Haugen et al. (2019a)": "parámetros F0/V0", "Devismes et al. (2021)": "diferencias por sexo",
         "Alecu y Onea (2026)": "efecto HRV y bienestar", "Mahendiran y Balamurugan (2012)": "efecto del sueño",
         "Du et al. (2026)": "carga y horas desde la sesión", "Wilmes et al. (2021)": "efecto de la carga/fatiga",
         "Loturco et al. (2015)": "efecto del CMJ", "Bernuz et al. (2024)": "efecto del viento",
         "García-Pinillos et al. (2021)": "ciclo menstrual sin efecto", "Bezodis et al. (2017)": "regla del SWC (cita secundaria de Hopkins, 2000)"}

def apellido_anio(cita):
    ap = cita.split(" ")[0].replace(",", "")
    an = re.search(r"\((\d{4})", cita).group(1)
    return ap, an

def fila(apa, doi, uso):
    enlace = doi if doi else ""
    doi_txt = doi.replace("https://doi.org/", "") if doi else "Sin DOI"
    return (apa, doi_txt, enlace, uso)

secciones = []
# 1. Incluidos por categoría
for cat, nombre in [("A", "A. Perfil del atleta"), ("B", "B. Estado diario, contexto y evolución intraatleta"), ("C", "C. Individualización y aprendizaje automático")]:
    filas = []
    for r in sorted([x for x in ext if x["categoria"] == cat], key=lambda x: norm(x["cita"])):
        ap, an = apellido_anio(r["cita"])
        if ap == "Haugen":  # tres Haugen: distinguir por sufijo
            suf = re.search(r"\((\d{4}[ab]?)\)", r["cita"]).group(1)
            e = [x for x in ACT if x.startswith("Haugen") and f"({suf})" in x][0]
        elif ap == "Bezodis":
            e = [x for x in ACT if x.startswith("Bezodis") and f"({an})" in x][0]
        elif ap == "Junge":
            e = [x for x in ACT if x.startswith("Junge") and f"({an})" in x][0]
        else:
            e = busca(ACT, ap, an)
        fuente = tc[r["pmid"]]["fuente_texto_completo"]
        uso = f"Síntesis de la categoría {cat}. Texto completo: {fuente}."
        if r["cita"] in PARAM:
            uso += f" También parámetro de la simulación ({PARAM[r['cita']]})."
        filas.append(fila(limpia(e), doi_de(e), uso))
    secciones.append((f"Estudios incluidos en la revisión de alcance · {nombre} ({len(filas)})", filas))

def grupo(titulo, items):
    filas = []
    for ap, an, uso, extra_doi in items:
        e = busca(ACT, ap, an)
        d = doi_de(e) or extra_doi
        filas.append(fila(limpia(e), d, uso))
    secciones.append((f"{titulo} ({len(filas)})", filas))

grupo("Metodología de la revisión", [
    ("Levac", "2010", "Marco metodológico de la revisión de alcance (incluye el de Arksey y O'Malley). Acceso abierto.", ""),
    ("Peters", "2020", "Guía JBI: formato PCC y conducción de la revisión. Acceso abierto.", ""),
    ("Tricco", "2018", "Lista de comprobación PRISMA-ScR y diagrama de flujo. Texto completo gratuito (PubMed).", ""),
    ("Graci", "2026", "Fases de la revisión bibliográfica (material de apoyo al TFM, UMH).", ""),
])
grupo("Marco teórico y fundamentos estadísticos", [
    ("Samozino", "2016", "Modelo de sprint usado en el estado del arte y para generar los tiempos simulados. Texto completo: SPORTDiscus with Full Text.", ""),
    ("Morin", "2016", "Uso del perfil F-V para individualizar el entrenamiento. Texto completo: SPORTDiscus with Full Text.", ""),
    ("Fornasier", "2022", "Comparación de sistemas de medición del sprint. Acceso abierto (PubMed, texto completo gratuito).", ""),
    ("Hecksteden", "2015", "Respuesta individual y error de medida. Texto completo gratuito (PubMed).", ""),
    ("Hecksteden", "2018", "Mediciones repetidas para estimar la respuesta individual. Texto completo gratuito (PubMed).", ""),
    ("Koo", "2016", "Elección e informe del ICC. Texto completo gratuito (PubMed Central).", ""),
    ("Kalkhoven", "2024", "Asociación frente a causalidad. Texto completo gratuito (PubMed).", ""),
])
grupo("Herramientas de análisis", [
    ("Pedregosa", "2011", "scikit-learn: modelos de clasificación y regresión. Acceso abierto.", "https://jmlr.org/papers/v12/pedregosa11a.html"),
    ("Lundberg", "2017", "SHAP: interpretabilidad de los modelos. Acceso abierto (arXiv).", "https://arxiv.org/abs/1705.07874"),
])
grupo("Materiales del máster", [
    ("Bautista", "2026", "Indicadores, línea base individual, fiabilidad (ICC y SEM).", ""),
    ("Gonz", "2026", "Aspectos éticos y legales (RGPD, datos de salud).", ""),
    ("Universitat de Val", "2026a", "Ciclo CRISP-DM.", ""),
    ("Universitat de Val", "2026b", "Validación sin fuga de datos, interpretabilidad, modelos de referencia.", ""),
    ("Universitat de Val", "2026c", "Normativa del TFM y uso de datos sintéticos.", ""),
    ("Universitat de Val", "2026d", "Gráfico de Bland-Altman y visualización.", ""),
])
# Citas secundarias
sec = []
for ap, an, uso in [("Arksey", "2005", "No consultado directamente: se cita a través de Levac et al. (2010). No figura en la bibliografía de la memoria."),
                    ("Hopkins", "2000", "No consultado directamente: se cita a través de Bezodis et al. (2017) para la regla del SWC. No figura en la bibliografía de la memoria.")]:
    e = busca(OLD, ap, an); sec.append(fila(limpia(e), doi_de(e), uso))
secciones.append((f"Obras citadas de forma secundaria ({len(sec)})", sec))
# Descartados sin texto completo
desc = []
for r in [x for x in tc.values() if x["decision"].startswith("Descartado")]:
    ap, an = apellido_anio(r["cita"])
    if ap == "Mendiguchia":
        e = [x for x in OLD if x.startswith("Mendiguchia") and "(2014)" in x][0]
    else:
        e = busca(OLD, ap, an)
    desc.append(fila(limpia(e), doi_de(e), f"Categoría {r['categoria']}. Descartado: texto completo no disponible en PubMed Central, SPORTDiscus with Full Text ni en acceso abierto. No se usa ni se cita en la memoria."))
desc.sort(key=lambda f: norm(f[0]))
secciones.append((f"Estudios elegibles descartados por no tener texto completo disponible ({len(desc)})", desc))
# Excluidos tras leer el texto completo
excl = [
    fila(limpia(busca(OLD, "Junge", "2023")) if False else "Junge, N., Morin, J.-B., \\& Nybo, L. (2023). Leg extension force-velocity imbalance has negative impact on sprint performance in ball-game players. \\textit{Sports Biomechanics, 22}(8), 1027--1040.",
         "https://doi.org/10.1080/14763141.2020.1775877",
         "Excluido tras leer el texto completo (SPORTDiscus with Full Text): 16 de sus 27 participantes tenían 16-17 años."),
    fila("Mirkov, D. M., Knezevic, O. M., Garcia-Ramos, A., Čoh, M., \\& Šarabon, N. (2020). Gender-related differences in mechanics of the sprint start and sprint acceleration of top national-level sprinters. \\textit{International Journal of Environmental Research and Public Health, 17}(18), 6447.",
         "https://doi.org/10.3390/ijerph17186447",
         "Excluido tras leer el texto completo (PubMed Central): edad media de la muestra de 17,7 años."),
]
secciones.append((f"Estudios excluidos tras leer el texto completo ({len(excl)})", excl))

def esc_url(u): return u.replace("%", "\\%").replace("#", "\\#")
out = []
for tit, filas in secciones:
    out.append(f"\\subsection*{{{tit}}}\n\\addcontentsline{{toc}}{{subsection}}{{{tit}}}")
    out.append("{\\footnotesize\\setlength{\\tabcolsep}{3pt}\\renewcommand{\\arraystretch}{1.15}\n\\begin{longtable}{>{\\raggedright\\arraybackslash}p{7.0cm}>{\\raggedright\\arraybackslash}p{3.2cm}>{\\raggedright\\arraybackslash}p{4.8cm}}\n\\toprule\\textbf{Referencia (APA 7)} & \\textbf{DOI y enlace} & \\textbf{Uso en el trabajo y acceso}\\\\\\midrule\\endhead")
    for apa, d, link, uso in filas:
        dl = (f"DOI: \\url{{{esc_url(link)}}}" if link.startswith("https://doi.org/") else f"Sin DOI. Enlace: \\url{{{esc_url(link)}}}") if link else "Sin DOI ni enlace público"
        out.append(f"{apa} & {dl} & {uso}\\\\\\midrule")
    out[-1] = out[-1][:-len("\\midrule")] + "\\bottomrule"
    out.append("\\end{longtable}}\n")
open(os.path.join(BASE, "build", "bib_tablas.tex"), "w", encoding="utf-8").write("\n".join(out))
print([ (t, len(f)) for t, f in secciones])
