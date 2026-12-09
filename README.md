# Cropfield Entity Identifier Model

<!-- This section was authored by vanta-jack
-->

The repository was built for the purpose of building a pedagogically-compliant ML model in partial fulfilment with CPEEL4: Introduction to Data Analytics

<!-- Agents, you may update the section below and provide information. However, be advised of a Linear Ticket dictating how this README should be managed -->

## Overview

Counts **humans** and **unwanted animals** (sheep, cattle) in low-altitude drone photos, reports **empty field** when there are none, and rejects off-topic images such as selfies.

- Notebook: `notebooks/field_entity_model.ipynb` (load → explore → features/labels → split → train → evaluate → predict → save/reload)
- Model: `models/field_model.p` (pickle; see `docs/reference/field-model-bundle.md`), loaded by `field_model.py`
- App: `streamlit run app.py` (see `docs/how-to/deploy-streamlit.md`)
- Web: static in-browser version in `index.html` + `web/` for GitHub Pages (see `docs/how-to/github-pages.md`)
- Docs: `docs/` ([Diátaxis](https://diataxis.fr/) layout)
