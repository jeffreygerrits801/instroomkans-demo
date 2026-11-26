# Instroomkans demo

Plaats deze artifacts in `demo/artifacts/`:

- `l2_prod_feb_xgboost.joblib`
- `feb_feature_catalog.csv`
- `feature_labels.csv` (optioneel; onbekende labels blijven zichtbaar als feature-naam)

Installeer de dependencies en start de app vanuit de `demo`-map:

```bash
pip install -r requirements.txt
streamlit run app.py
```

De app gebruikt de catalogusvolgorde voor modelinvoer. Features zonder waarnemingen in de trainingsdata zijn niet selecteerbaar.


App herstarten:

cd demo
.\.venv\Scripts\python.exe -m streamlit run app.py