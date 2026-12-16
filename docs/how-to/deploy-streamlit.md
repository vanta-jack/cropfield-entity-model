# How to run and deploy the Streamlit app

`app.py` loads `models/field_model.p` and lets you upload a photo or pick one from `samples/`. It needs only the packages in `requirements.txt` (no PyTorch).

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Open http://localhost:8501. Add `?sample=sheep_cattle_1` (or any file name in `samples/` without `.jpg`) to preselect a sample.

## Deploy to Streamlit Community Cloud

1. Push this repo to GitHub. `models/field_model.p` is 53.5 MB, under GitHub's 100 MB per-file limit, so plain git works.
2. Sign in at https://share.streamlit.io with GitHub and choose **Create app → Deploy a public app from GitHub**.
3. Repository: this repo. Branch: `main`. Main file path: `app.py`.
4. Under **Advanced settings**, pick Python 3.12 or 3.10. No secrets are needed.
5. Click **Deploy**. The first build installs `requirements.txt` and takes a few minutes.

## Updating the model

Re-run the notebook, then copy `notebooks/outputs/field_model.p` to `models/field_model.p` and push. Streamlit Cloud redeploys on every push to the selected branch.
