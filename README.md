# field-entity-model

CPEEL4 toy model: counts **humans** and **unwanted animals** (sheep, cattle) in low-altitude drone photos, reports **empty field** when there are none, and rejects off-topic images such as selfies.

- Notebook: `notebooks/field_entity_model.ipynb` (load → explore → features/labels → split → train → evaluate → predict → save/reload)
- Model: `models/field_model.p` (pickle; see `docs/reference/field-model-bundle.md`), loaded by `field_model.py`
- App: `streamlit run app.py` (see `docs/how-to/deploy-streamlit.md`)
- Docs: `docs/` ([Diátaxis](https://diataxis.fr/) layout)
