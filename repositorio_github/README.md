# Factores asociados al rendimiento en sprint lineal en deportistas adultos

Repositorio del Trabajo Fin de Máster de **Juan José García López** (Máster en Big Data e Inteligencia Artificial en el Deporte, Universitat de València). Contiene el código, los datos y las fuentes necesarias para reproducir la revisión de alcance y la prueba de concepto.

## Contenido
- `code/poc_sprint.py`: generación de los datos sintéticos y análisis completo de la prueba de concepto (semilla 2026).
- `code/TFM_sprint_Colab.ipynb`: el mismo análisis en un cuaderno de Google Colab.
- `code/extraccion.py`: tabla de extracción de los 42 estudios incluidos y tabla de disponibilidad del texto completo de los 62 estudios elegibles.
- `code/figuras_revision.py`: diagrama PRISMA-ScR y mapa de la evidencia.
- `code/bibliografia_clasificada.py`: tablas del documento de bibliografía clasificada.
- `data/`: datos 100 % sintéticos (sin información de personas reales), resultados, `tabla_extraccion.csv`, `texto_completo.csv` y ecuaciones de búsqueda de PubMed, Scopus, Web of Science y SPORTDiscus with Full Text (14-15/12/2026).
- `figs/`: figuras de la memoria.
- `latex/` y `bib/`: fuentes LaTeX de la memoria, la guía y la bibliografía.

## Reproducir el análisis
```bash
pip install numpy pandas scipy statsmodels pingouin scikit-learn shap matplotlib seaborn
python code/poc_sprint.py
python code/extraccion.py
python code/figuras_revision.py
```
