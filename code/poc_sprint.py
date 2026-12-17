# -*- coding: utf-8 -*-
"""
TFM: prueba de concepto (datos sintéticos)
Modelo individualizado de los factores que suben o bajan la velocidad de sprint lineal (30 m)
en atletas adultos amateurs federados.

Autor: Juan José García López. Máster en Big Data e IA en el Deporte (UV)
Ejecutar:  python poc_sprint.py   (o celda a celda en Google Colab)
Requisitos: numpy, pandas, scipy, statsmodels, pingouin, scikit-learn, shap, matplotlib, seaborn
"""
# =============================================================================
# 0. LIBRERÍAS Y CONFIGURACIÓN (todas al principio, como se pide en el máster)
# =============================================================================
import os, json, warnings
import numpy as np
import pandas as pd
from scipy.optimize import brentq
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.outliers_influence import variance_inflation_factor
import pingouin as pg
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, balanced_accuracy_score, f1_score, confusion_matrix, mean_absolute_error
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, GroupKFold, LeaveOneGroupOut
from sklearn.dummy import DummyClassifier
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")
SEED = 2026
rng = np.random.default_rng(SEED)
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA, FIGS = os.path.join(BASE, "data"), os.path.join(BASE, "figs")
os.makedirs(DATA, exist_ok=True); os.makedirs(FIGS, exist_ok=True)
sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)
RES = {}  # resultados numéricos que se citan en la memoria

# =============================================================================
# 1. CAPTURA: GENERACIÓN DE DATOS SINTÉTICOS
#    Parámetros informados por la revisión de alcance (ver memoria, tabla 4)
# =============================================================================
N_ATL, N_SES, DIST = 20, 36, 30.0          # 20 atletas, 36 sesiones (3/semana x 12 semanas), 30 m

def tiempo_sprint(F0, V0, d=DIST):
    """Tiempo para recorrer d metros según el modelo macroscópico de Samozino et al. (2016):
    v(t) = V0 (1 - e^(-t/tau)),  tau = V0 / F0  (F0 en N/kg = aceleración inicial)."""
    tau = V0 / F0
    pos = lambda t: V0 * (t + tau * np.exp(-t / tau) - tau) - d
    return brentq(pos, 0.1, 20)

# --- 1a. Perfil de cada atleta (diferencias ENTRE atletas) ---
sexo = np.array(["H"] * 10 + ["M"] * 10)
masa = np.where(sexo == "H", rng.normal(74, 7, N_ATL), rng.normal(60, 6, N_ATL))
F0 = np.where(sexo == "H", rng.normal(7.6, 0.7, N_ATL), rng.normal(6.9, 0.6, N_ATL))   # N/kg
V0 = np.where(sexo == "H", rng.normal(8.9, 0.5, N_ATL), rng.normal(7.9, 0.45, N_ATL))  # m/s
Pmax = F0 * V0 / 4                                   # W/kg
SFV = -F0 / V0                                       # pendiente F-V
t30_base = np.array([tiempo_sprint(f, v) for f, v in zip(F0, V0)])
orient_fuerza = (SFV - SFV.mean()) / SFV.std() * -1  # +: perfil más orientado a fuerza (pendiente más negativa)

# --- 1b. Sensibilidades INDIVIDUALES verdaderas (% de cambio del tiempo por 1 DE intraatleta) ---
#     Signo negativo = la variable hace al atleta MÁS RÁPIDO (menos tiempo)
true = pd.DataFrame({
    "atleta": np.arange(N_ATL),
    "b_hrv":      rng.normal(-0.45, 0.25, N_ATL),
    "b_sueno":    rng.normal(-0.35, 0.20, N_ATL),
    "b_bienestar":rng.normal(-0.30, 0.20, N_ATL),
    "b_carga48":  0.50 + 0.30 * orient_fuerza + rng.normal(0, 0.15, N_ATL),  # los perfiles de fuerza toleran peor la carga
    "b_cmj":      rng.normal(-0.40, 0.20, N_ATL),
})
B_VIENTO = -0.03     # s por cada +1 m/s de viento a favor (Bernuz et al., 2024)
B_TEMP = -0.04       # % por ºC entre 10 y 25 ºC (valor supuesto)
EF_HORAS = {24: 0.25, 48: 0.0, 72: -0.15}   # % según horas desde la última sesión intensa (Du et al., 2026)
CV_ENSAYO = 1.2      # % error técnico por ensayo (valor supuesto)

filas = []
for a in range(N_ATL):
    R = 0.0
    horas = rng.choice([24, 48, 72], size=N_SES, p=[0.4, 0.4, 0.2])
    carga = rng.normal(600, 150, N_SES).clip(150, 1100)          # sRPE acumulada 48 h (UA)
    for s in range(N_SES):
        # estado latente de "disposición" con memoria (AR1) que empeora con la carga
        R = 0.5 * R + rng.normal(0, 0.8) - 0.35 * (carga[s] - 600) / 150
        hrv = 4.2 + 0.25 * (0.6 * R + rng.normal(0, 0.8))          # LnRMSSD
        sueno = 7.2 + 0.35 * R + rng.normal(0, 0.6)                  # horas
        bienestar = 18 + 1.5 * R + rng.normal(0, 1.5)               # escala 5-25 (Hooper/McLean)
        cmj = 0.0 + 1.8 * R - 0.8 * (carga[s] - 600) / 150 + rng.normal(0, 1.5)  # % vs. su media
        viento = rng.uniform(-2, 2)
        temp = rng.uniform(8, 26)
        fase = (rng.choice(["folicular", "lutea", "menstrual"]) if sexo[a] == "M" else "no_aplica")
        filas.append(dict(atleta=a, sesion=s, sexo=sexo[a], horas=horas[s], carga48=carga[s], hrv=hrv,
                          sueno=sueno, bienestar=bienestar, cmj=cmj, viento=viento, temp=temp, fase=fase))
df = pd.DataFrame(filas)

# z-score INTRAATLETA de los predictores (línea base individual, Módulo 5 Tema 4)
PRED = ["hrv", "sueno", "bienestar", "carga48", "cmj"]
for p in PRED:
    df["z_" + p] = df.groupby("atleta")[p].transform(lambda x: (x - x.mean()) / x.std())

# tiempo verdadero de cada sesión
pct = np.zeros(len(df))
for i, r in df.iterrows():
    t = true.loc[r.atleta]
    pct[i] = (t.b_hrv * r.z_hrv + t.b_sueno * r.z_sueno + t.b_bienestar * r.z_bienestar +
              t.b_carga48 * r.z_carga48 + t.b_cmj * r.z_cmj + B_TEMP * (np.clip(r.temp, 10, 25) - 17.5) +
              EF_HORAS[r.horas])
df["t_verdadero"] = t30_base[df.atleta] * (1 + pct / 100) + B_VIENTO * df.viento
# dos ensayos por sesión con error técnico
for k in (1, 2):
    df[f"ensayo{k}"] = df.t_verdadero * (1 + rng.normal(0, CV_ENSAYO / 100, len(df)))
df["t30"] = df[["ensayo1", "ensayo2"]].min(axis=1)        # se registra el mejor ensayo
# algunos datos faltantes y un atípico para practicar la limpieza
miss = rng.choice(len(df), 12, replace=False); df.loc[miss[:6], "hrv"] = np.nan; df.loc[miss[6:], "sueno"] = np.nan
df.loc[rng.integers(len(df)), "t30"] = 9.99    # error de registro
perfil = pd.DataFrame(dict(atleta=np.arange(N_ATL), sexo=sexo, masa=masa.round(1), F0=F0.round(2), V0=V0.round(2),
                           Pmax=Pmax.round(2), SFV=SFV.round(3), t30_base=t30_base.round(3)))
df.round(4).to_csv(os.path.join(DATA, "sesiones_crudo.csv"), index=False)
perfil.to_csv(os.path.join(DATA, "perfil_atletas.csv"), index=False)
true.round(4).to_csv(os.path.join(DATA, "sensibilidades_verdaderas.csv"), index=False)

# =============================================================================
# 2. LIMPIEZA (Módulo 2: nulos, atípicos)
# =============================================================================
n0 = len(df)
q1, q3 = df.t30.quantile([.25, .75]); iqr = q3 - q1
atip = (df.t30 > q3 + 3 * iqr) | (df.t30 < q1 - 3 * iqr)
df = df[~atip].copy()
for p in ["hrv", "sueno"]:   # imputación por la mediana del propio atleta
    df[p] = df.groupby("atleta")[p].transform(lambda x: x.fillna(x.median()))
for p in PRED:
    df["z_" + p] = df.groupby("atleta")[p].transform(lambda x: (x - x.mean()) / x.std())
RES["limpieza"] = dict(filas_iniciales=n0, atipicos_eliminados=int(atip.sum()), nulos_imputados=12, filas_finales=len(df))

# =============================================================================
# 3. FIABILIDAD DEL TEST Y SWC (Módulo 5, Tema 3)
# =============================================================================
largo = df.melt(id_vars=["atleta", "sesion"], value_vars=["ensayo1", "ensayo2"], var_name="ensayo", value_name="t")
largo["id"] = largo.atleta.astype(str) + "_" + largo.sesion.astype(str)
icc = pg.intraclass_corr(data=largo, targets="id", raters="ensayo", ratings="t")
icc31 = float(icc.set_index("Type").loc["ICC(C,1)", "ICC"]); icc_ci = str(icc.set_index("Type").loc["ICC(C,1)", "CI95"])  # ICC(3,1): consistencia, medida única (en versiones antiguas de pingouin se llama "ICC3")
dif = df.ensayo1 - df.ensayo2
TE = dif.std() / np.sqrt(2)                              # error típico (s)
CVte = 100 * TE / df[["ensayo1", "ensayo2"]].values.mean()
SEM = largo.t.std() * np.sqrt(1 - icc31)
sd_entre = df.groupby("atleta").t30.mean().std()
SWC = 0.2 * sd_entre                                     # 0,2 x DE entre sujetos (Hopkins, 2000, citado en Bezodis et al., 2017)
SWCpct = 100 * SWC / df.t30.mean()
RES["fiabilidad"] = dict(ICC31=round(icc31, 3), ICC31_IC95=icc_ci, TE_s=round(TE, 4), CV_TE_pct=round(CVte, 2), SEM_s=round(SEM, 4),
                         DE_entre_s=round(sd_entre, 3), SWC_s=round(SWC, 4), SWC_pct=round(SWCpct, 2))

fig, ax = plt.subplots(figsize=(6, 4))
m = (df.ensayo1 + df.ensayo2) / 2
ax.scatter(m, dif, s=10, alpha=.5)
for y, ls in [(dif.mean(), "-"), (dif.mean() + 1.96 * dif.std(), "--"), (dif.mean() - 1.96 * dif.std(), "--")]:
    ax.axhline(y, color="crimson", ls=ls, lw=1)
ax.set(xlabel="Media de los dos ensayos (s)", ylabel="Ensayo 1 − ensayo 2 (s)", title="Bland-Altman test-retest del sprint de 30 m")
fig.tight_layout(); fig.savefig(os.path.join(FIGS, "fig04_bland_altman.png"), dpi=200); plt.close(fig)

# =============================================================================
# 4. LÍNEA BASE INDIVIDUAL Y VARIABLE OBJETIVO
# =============================================================================
df["media_atleta"] = df.groupby("atleta").t30.transform("mean")
df["delta_pct"] = 100 * (df.t30 - df.media_atleta) / df.media_atleta     # + = más lento que su media
df["clase"] = np.select([df.delta_pct < -SWCpct, df.delta_pct > SWCpct], ["mejora", "empeora"], "estable")
RES["clases"] = df.clase.value_counts().to_dict()

fig, ax = plt.subplots(figsize=(9, 4))
orden = df.groupby("atleta").t30.mean().sort_values().index
sns.boxplot(data=df, x="atleta", y="delta_pct", order=orden, ax=ax, color="#9ecae1", fliersize=2)
ax.axhspan(-SWCpct, SWCpct, color="grey", alpha=.25, label=f"Zona estable (±SWC = {SWCpct:.2f} %)")
ax.set(xlabel="Atleta (ordenado de más rápido a más lento)", ylabel="Desviación respecto a su media (%)",
       title="Variabilidad diaria intraatleta del tiempo en 30 m")
ax.legend(loc="upper right"); fig.tight_layout(); fig.savefig(os.path.join(FIGS, "fig05_variabilidad_intra.png"), dpi=200); plt.close(fig)

# =============================================================================
# 5. PERFILES DE ATLETA: PCA + K-MEANS (Módulo 3 Tema 2; Módulo 6 Tema 5)
# =============================================================================
Xp = perfil[["masa", "F0", "V0", "Pmax", "SFV", "t30_base"]].copy()
Xp["sexo_h"] = (perfil.sexo == "H").astype(int)
Xs = StandardScaler().fit_transform(Xp)
pca = PCA(n_components=2, random_state=SEED).fit(Xs); comp = pca.transform(Xs)
sil = {k: silhouette_score(Xs, KMeans(k, n_init=20, random_state=SEED).fit_predict(Xs)) for k in range(2, 6)}
k_opt = max(sil, key=sil.get)
km = KMeans(k_opt, n_init=20, random_state=SEED).fit(Xs)
perfil["cluster"] = km.labels_
# etiqueta interpretable de cada clúster según su potencia máxima media (Pmax)
orden_cl = perfil.groupby("cluster").Pmax.mean().sort_values(ascending=False).index.tolist()
nombres = {c: n for c, n in zip(orden_cl, ["Perfil alta potencia", "Perfil baja potencia", "Perfil intermedio", "Perfil 4", "Perfil 5"])}
perfil["perfil"] = perfil.cluster.map(nombres)
df = df.merge(perfil[["atleta", "cluster", "perfil", "F0", "V0", "Pmax", "SFV"]], on="atleta")
RES["pca"] = dict(varianza_explicada=[round(v, 3) for v in pca.explained_variance_ratio_], silhouette={k: round(v, 3) for k, v in sil.items()},
                  k=k_opt, tamanos=perfil.perfil.value_counts().to_dict(),
                  medias=perfil.groupby("perfil")[["F0", "V0", "Pmax", "SFV", "t30_base"]].mean().round(2).to_dict(orient="index"),
                  sexo=pd.crosstab(perfil.perfil, perfil.sexo).to_dict(orient="index"),
                  cargas_pca=pd.DataFrame(pca.components_.T, index=Xp.columns, columns=["CP1", "CP2"]).round(2).to_dict())

fig, ax = plt.subplots(figsize=(6, 4.5))
for c in perfil.cluster.unique():
    sel = perfil.cluster == c
    ax.scatter(comp[sel, 0], comp[sel, 1], s=60, label=nombres[c])
for i in range(N_ATL):
    ax.annotate(str(i), comp[i], fontsize=7, xytext=(3, 3), textcoords="offset points")
ax.set(xlabel=f"CP1 ({pca.explained_variance_ratio_[0]*100:.0f} %)", ylabel=f"CP2 ({pca.explained_variance_ratio_[1]*100:.0f} %)",
       title=f"Perfiles de atleta (PCA + K-means, k = {k_opt})")
ax.legend(); fig.tight_layout(); fig.savefig(os.path.join(FIGS, "fig06_pca_clusters.png"), dpi=200); plt.close(fig)

# =============================================================================
# 6. MODELO EXPLICATIVO: REGRESIÓN LINEAL MÚLTIPLE POR PERFIL (Módulo 3 Tema 1)
# =============================================================================
df["horas_c"] = df.horas.astype(str)
formula = "delta_pct ~ z_hrv + z_sueno + z_bienestar + z_carga48 + z_cmj + viento + temp + C(horas_c, Treatment('48'))"
Xv = df[["z_hrv", "z_sueno", "z_bienestar", "z_carga48", "z_cmj", "viento", "temp"]]
vif = {c: round(variance_inflation_factor(sm.add_constant(Xv).values, i + 1), 2) for i, c in enumerate(Xv.columns)}
RES["vif"] = vif
coefs = []
for nom, g in df.groupby("perfil"):
    mod = smf.ols(formula, data=g).fit()
    ci = mod.conf_int()
    for v in ["z_hrv", "z_sueno", "z_bienestar", "z_carga48", "z_cmj", "viento"]:
        coefs.append(dict(perfil=nom, variable=v, beta=mod.params[v], lo=ci.loc[v, 0], hi=ci.loc[v, 1], p=mod.pvalues[v],
                          r2=mod.rsquared, n=int(mod.nobs)))
coefs = pd.DataFrame(coefs)
# valores verdaderos medios por perfil (para comprobar si el método los recupera)
tm = true.merge(perfil[["atleta", "perfil"]]).groupby("perfil")[["b_hrv", "b_sueno", "b_bienestar", "b_carga48", "b_cmj"]].mean()
mapv = {"z_hrv": "b_hrv", "z_sueno": "b_sueno", "z_bienestar": "b_bienestar", "z_carga48": "b_carga48", "z_cmj": "b_cmj"}
coefs["verdadero"] = [tm.loc[r.perfil, mapv[r.variable]] if r.variable in mapv else 100 * B_VIENTO / df.t30.mean() for r in coefs.itertuples()]
coefs.round(4).to_csv(os.path.join(DATA, "coeficientes_ols_por_perfil.csv"), index=False)
RES["ols"] = coefs.round(3).to_dict(orient="records")

etiq = {"z_hrv": "HRV (LnRMSSD)", "z_sueno": "Horas de sueño", "z_bienestar": "Bienestar", "z_carga48": "Carga 48 h (sRPE)",
        "z_cmj": "CMJ del día", "viento": "Viento (+1 m/s)"}
fig, ax = plt.subplots(figsize=(7.5, 4.8))
perfs = sorted(coefs.perfil.unique()); off = np.linspace(-0.25, 0.25, len(perfs))
vars_ = list(etiq)
for j, p in enumerate(perfs):
    g = coefs[coefs.perfil == p].set_index("variable").loc[vars_]
    y = np.arange(len(vars_)) + off[j]
    ax.errorbar(g.beta, y, xerr=[g.beta - g.lo, g.hi - g.beta], fmt="o", capsize=3, label=f"{p} (estimado)")
    ax.scatter(g.verdadero, y, marker="x", color="k", zorder=5, label="Valor verdadero" if j == 0 else None)
ax.axvline(0, color="grey", lw=1); ax.set_yticks(range(len(vars_))); ax.set_yticklabels([etiq[v] for v in vars_])
ax.set(xlabel="Efecto sobre el tiempo de 30 m (% por 1 DE; viento: % por m/s)\n(negativo: más rápido; positivo: más lento)",
       title="Regresión lineal múltiple por perfil (IC 95 %)")
ax.legend(fontsize=8, loc="lower right"); fig.tight_layout(); fig.savefig(os.path.join(FIGS, "fig07_coef_ols.png"), dpi=200); plt.close(fig)

# =============================================================================
# 7. MODELO PREDICTIVO-DECISIONAL: CLASIFICACIÓN MEJORA/ESTABLE/EMPEORA (Módulo 6)
#    Validación dejando fuera atletas completos (LOOCV adaptado a grupos)
# =============================================================================
FEATS = ["z_hrv", "z_sueno", "z_bienestar", "z_carga48", "z_cmj", "viento", "temp", "horas", "F0", "V0", "SFV", "cluster"]
# to_numpy() asegura arrays de NumPy aunque pandas use su tipo de texto propio (necesario en Colab)
X, y, grp = df[FEATS].to_numpy(dtype=float), df.clase.to_numpy(dtype=object), df.atleta.to_numpy()
modelos = {
    "Regresión logística": (Pipeline([("esc", StandardScaler()), ("m", LogisticRegression(max_iter=2000, class_weight="balanced"))]),
                            {"m__C": [0.1, 1, 10]}),
    "Random Forest": (Pipeline([("m", RandomForestClassifier(random_state=SEED, class_weight="balanced"))]),
                      {"m__n_estimators": [300], "m__max_depth": [3, 6], "m__min_samples_leaf": [5, 15]}),
    "Gradient Boosting": (Pipeline([("m", GradientBoostingClassifier(random_state=SEED))]),
                          {"m__n_estimators": [150], "m__max_depth": [2, 3], "m__learning_rate": [0.05, 0.1]}),
}
logo = LeaveOneGroupOut()
preds = {n: np.empty(len(y), dtype=object) for n in modelos}
preds["Clase mayoritaria (referencia)"] = np.empty(len(y), dtype=object)
for tr, te in logo.split(X, y, grp):
    for n, (pipe, grid) in modelos.items():
        gs = GridSearchCV(pipe, grid, cv=GroupKFold(4), scoring="balanced_accuracy", n_jobs=-1)
        gs.fit(X[tr], y[tr], groups=grp[tr])
        preds[n][te] = gs.predict(X[te])
    preds["Clase mayoritaria (referencia)"][te] = DummyClassifier(strategy="most_frequent").fit(X[tr], y[tr]).predict(X[te])
clases = ["mejora", "estable", "empeora"]
met = {n: dict(balanced_accuracy=round(balanced_accuracy_score(y, p), 3), f1_macro=round(f1_score(y, p, average="macro"), 3))
       for n, p in preds.items()}
RES["clasificacion"] = met
fig, axs = plt.subplots(1, 3, figsize=(13, 4))
for ax, n in zip(axs, modelos):
    cm = confusion_matrix(y, preds[n], labels=clases)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, xticklabels=clases, yticklabels=clases, ax=ax)
    ax.set(title=f"{n}\nexactitud equilibrada = {met[n]['balanced_accuracy']:.2f}", xlabel="Predicho", ylabel="Real")
fig.tight_layout(); fig.savefig(os.path.join(FIGS, "fig08_matrices_confusion.png"), dpi=200); plt.close(fig)

# =============================================================================
# 8. INTERPRETABILIDAD CON SHAP: GLOBAL Y POR ATLETA (Módulo 6)
# =============================================================================
FEATS_R = ["z_hrv", "z_sueno", "z_bienestar", "z_carga48", "z_cmj", "viento", "temp", "horas"]
gbr = GradientBoostingRegressor(n_estimators=300, max_depth=2, learning_rate=0.05, random_state=SEED)
# error de predicción fuera de muestra (dejando fuera atletas)
pred_r = np.zeros(len(df))
for tr, te in logo.split(df, groups=grp):
    pred_r[te] = GradientBoostingRegressor(n_estimators=300, max_depth=2, learning_rate=0.05, random_state=SEED).fit(
        df.iloc[tr][FEATS_R], df.iloc[tr].delta_pct).predict(df.iloc[te][FEATS_R])
df["pred_delta"] = pred_r
RES["regresion_gb"] = dict(MAE_pct=round(mean_absolute_error(df.delta_pct, pred_r), 3),
                           MAE_referencia_pct=round(mean_absolute_error(df.delta_pct, np.zeros(len(df))), 3),
                           r=round(np.corrcoef(df.delta_pct, pred_r)[0, 1], 3))
# modelo con interacciones perfil x estado para SHAP individual: un GB por atleta sería inviable (36 obs);
# se entrena un GB global con variables de perfil, y se resumen los SHAP de cada atleta.
FEATS_I = FEATS_R + ["F0", "V0", "SFV"]
gbi = GradientBoostingRegressor(n_estimators=400, max_depth=3, learning_rate=0.05, random_state=SEED).fit(df[FEATS_I], df.delta_pct)
expl = shap.TreeExplainer(gbi); sv = expl.shap_values(df[FEATS_I])
nombres_f = {"z_hrv": "HRV", "z_sueno": "Sueño", "z_bienestar": "Bienestar", "z_carga48": "Carga 48 h", "z_cmj": "CMJ",
             "viento": "Viento", "temp": "Temperatura", "horas": "Horas desde sesión", "F0": "F0", "V0": "V0", "SFV": "Pendiente F-V"}
plt.figure()
shap.summary_plot(sv, df[FEATS_I].rename(columns=nombres_f), show=False, plot_size=(7.5, 5))
plt.title("SHAP global: impacto de cada variable en la desviación del tiempo (%)")
plt.xlabel("Valor SHAP (negativo: más rápido; positivo: más lento)")
plt.tight_layout(); plt.savefig(os.path.join(FIGS, "fig09_shap_global.png"), dpi=200); plt.close()

# pendiente SHAP individual: para cada atleta y variable, pendiente de SHAP frente a la variable
indiv = []
for a, g in df.groupby("atleta"):
    idx = g.index
    row = {"atleta": a}
    for v in ["z_hrv", "z_sueno", "z_bienestar", "z_carga48", "z_cmj"]:
        j = FEATS_I.index(v)
        row[v] = np.polyfit(df.loc[idx, v], sv[idx, j], 1)[0]
    # comparación: regresión OLS por atleta (36 obs, por debajo de la regla de 10 obs/variable)
    o = smf.ols("delta_pct ~ z_hrv + z_sueno + z_bienestar + z_carga48 + z_cmj + viento", data=g).fit()
    for v in ["z_hrv", "z_sueno", "z_bienestar", "z_carga48", "z_cmj"]:
        row["ols_" + v] = o.params[v]
    indiv.append(row)
indiv = pd.DataFrame(indiv)
rec = {}
for v, b in mapv.items():
    rec[v] = dict(r_shap=round(np.corrcoef(indiv[v], true[b])[0, 1], 2), r_ols_individual=round(np.corrcoef(indiv["ols_" + v], true[b])[0, 1], 2),
                  signo_correcto_shap=round(float(np.mean(np.sign(indiv[v]) == np.sign(true[b]))), 2))
RES["recuperacion_individual"] = rec
indiv.round(4).to_csv(os.path.join(DATA, "perfil_influencias_individual.csv"), index=False)

fig, axs = plt.subplots(1, 2, figsize=(11, 6), sharey=True)
M1 = indiv.set_index("atleta")[list(mapv)].rename(columns={k: nombres_f[k] for k in mapv})
M2 = true.set_index("atleta")[list(mapv.values())].copy()
M2.columns = M1.columns
lim = np.abs(M2.values).max()
sns.heatmap(M1 / np.abs(M1.values).max() * lim, cmap="RdBu_r", center=0, ax=axs[0], cbar=False, annot=np.where(M1.values > 0, "+", "−"), fmt="")
axs[0].set(title="Estimado (pendiente SHAP, reescalada)", ylabel="Atleta")
sns.heatmap(M2, cmap="RdBu_r", center=0, ax=axs[1], vmin=-lim, vmax=lim, annot=np.where(M2.values > 0, "+", "−"), fmt="",
            cbar_kws={"label": "% del tiempo por 1 DE (rojo = le hace más lento)"})
axs[1].set(title="Verdadero (simulación)", ylabel="")
fig.suptitle("Perfil personal de influencias: qué sube (rojo) o baja (azul) el tiempo de cada atleta")
fig.tight_layout(); fig.savefig(os.path.join(FIGS, "fig10_mapa_individual.png"), dpi=200); plt.close(fig)

# =============================================================================
# 9. REGLA DE DECISIÓN (SEMÁFORO) Y EVALUACIÓN
# =============================================================================
df["semaforo"] = np.select([df.pred_delta < -SWCpct / 2, df.pred_delta > SWCpct / 2], ["verde", "rojo"], "ambar")
sem = df.groupby("semaforo").agg(n=("delta_pct", "size"), delta_medio=("delta_pct", "mean"),
                                 prop_empeora=("clase", lambda x: (x == "empeora").mean()),
                                 prop_mejora=("clase", lambda x: (x == "mejora").mean())).round(3)
RES["semaforo"] = sem.to_dict(orient="index")
a_ej = int(df.groupby("atleta").delta_pct.std().idxmax())
g = df[df.atleta == a_ej].sort_values("sesion")
col = {"verde": "#2ca25f", "ambar": "#feb24c", "rojo": "#de2d26"}
fig, ax = plt.subplots(figsize=(9, 3.8))
ax.plot(g.sesion, g.delta_pct, "-o", color="k", ms=4, lw=1, label="Desviación observada")
ax.scatter(g.sesion, np.full(len(g), g.delta_pct.min() - 0.6), c=g.semaforo.map(col), s=70, marker="s", label="Semáforo (predicho antes del test)")
ax.axhspan(-SWCpct, SWCpct, color="grey", alpha=.2)
ax.set(xlabel="Sesión", ylabel="Desviación del tiempo (%)", title=f"Atleta {a_ej}: semáforo predicho vs. resultado observado")
ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2); fig.tight_layout(); fig.savefig(os.path.join(FIGS, "fig11_semaforo.png"), dpi=200); plt.close(fig)
RES["atleta_ejemplo"] = a_ej

df.round(4).to_csv(os.path.join(DATA, "sesiones_procesado.csv"), index=False)
with open(os.path.join(DATA, "resultados.json"), "w", encoding="utf-8") as f:
    json.dump(RES, f, ensure_ascii=False, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print(json.dumps(RES, ensure_ascii=False, indent=1, default=str))
