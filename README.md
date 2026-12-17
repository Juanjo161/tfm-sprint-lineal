# Factores asociados al rendimiento en sprint lineal en deportistas adultos

Repositorio del Trabajo Fin de Máster de Juan José García López (Máster en Big Data e Inteligencia Artificial en el Deporte, Universitat de València). Contiene el código y los datos necesarios para reproducir la revisión de alcance y la prueba de concepto.

## Contenido
- `code/TFM_sprint_Colab.ipynb`: cuaderno de Google Colab con la generación de los datos sintéticos y el análisis completo de la prueba de concepto, semilla 2026 ([abrir en Colab](https://colab.research.google.com/github/Juanjo161/tfm-sprint-lineal/blob/main/code/TFM_sprint_Colab.ipynb)).
- `code/extraccion.py`: tabla de extracción de los 42 estudios incluidos y tabla de disponibilidad del texto completo de los 62 estudios elegibles.
- `code/figuras_revision.py`: diagrama PRISMA-ScR y mapa de la evidencia.
- `data/`: datos 100 % sintéticos (sin información de personas reales), resultados, `tabla_extraccion.csv`, `texto_completo.csv` y ecuaciones de búsqueda de PubMed, Scopus, Web of Science y SPORTDiscus with Full Text (14-15/12/2026).
- `figs/`: figuras de la memoria.

## Reproducir el análisis
- **Prueba de concepto:** abre el cuaderno en Colab con el enlace de arriba y usa *Entorno de ejecución → Ejecutar todas* (unos 15 minutos). La primera celda instala las versiones usadas en la memoria. También puede ejecutarse en local con Jupyter.
- **Revisión de alcance:**
```bash
pip install numpy pandas matplotlib seaborn
python code/extraccion.py
python code/figuras_revision.py
```
