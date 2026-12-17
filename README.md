# Factores asociados al rendimiento en sprint lineal en deportistas adultos

Repositorio del Trabajo Fin de Máster de **Juan José García López** (Máster en Big Data e Inteligencia Artificial en el Deporte, Universitat de València). Contiene el código y los datos necesarios para reproducir la revisión de alcance y la prueba de concepto.

## Contenido
- `code/poc_sprint.py`: generación de los datos sintéticos y análisis completo de la prueba de concepto (semilla 2026).
- `code/TFM_sprint_Colab.ipynb`: el mismo análisis en un cuaderno de Google Colab ([abrir en Colab](https://colab.research.google.com/github/Juanjo161/tfm-sprint-lineal/blob/main/code/TFM_sprint_Colab.ipynb)).
- `code/extraccion.py`: tabla de extracción de los 42 estudios incluidos y tabla de disponibilidad del texto completo de los 62 estudios elegibles.
- `code/figuras_revision.py`: diagrama PRISMA-ScR y mapa de la evidencia.
- `data/`: datos 100 % sintéticos (sin información de personas reales), resultados, `tabla_extraccion.csv`, `texto_completo.csv` y ecuaciones de búsqueda de PubMed, Scopus, Web of Science y SPORTDiscus with Full Text (14-15/12/2026).
- `figs/`: figuras de la memoria.

## Reproducir el análisis
```bash
pip install numpy pandas scipy statsmodels matplotlib seaborn scikit-learn==1.9.1 shap==0.54.1 pingouin==0.7.0
python code/poc_sprint.py
python code/extraccion.py
python code/figuras_revision.py
```
