# Genera la tabla del Anexo A (LaTeX) a partir de data/tabla_extraccion.csv
import pandas as pd, os
d = pd.read_csv("data/tabla_extraccion.csv")
esc = lambda s: str(s).replace("&", "\\&").replace("%", "\\%").replace("_", "\\_").replace("#", "\\#")
cat = {"A": "A. Perfil del atleta (diferencias entre atletas)", "B": "B. Estado diario, contexto y evolución intraatleta", "C": "C. Individualización y aprendizaje automático"}
out = []
for c in "ABC":
    out.append(f"\\multicolumn{{5}}{{l}}{{\\textbf{{{cat[c]}}}}}\\\\\\midrule")
    for r in d[d.categoria == c].itertuples():
        n = "--" if pd.isna(r.n) else int(r.n)
        out.append(f"{esc(r.cita)} & {esc(r.deporte_poblacion)}; n = {n}; {esc(r.sexo)}; {esc(r.nivel)} & {esc(r.diseno)}; {esc(r.medida_sprint)} & {esc(r.factores)} & {esc(r.hallazgo)} \\\\")
    out.append("\\midrule")
open("build/anexo_tabla.tex", "w").write("\n".join(out[:-1]))
print("ok", len(d))
