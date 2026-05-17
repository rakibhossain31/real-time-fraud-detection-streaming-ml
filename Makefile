.PHONY: install test train demo api dashboard clean
install:
	pip install -r requirements.txt
test:
	pytest -q
train:
	python scripts/train_model.py --rows 15000
demo:
	python scripts/run_demo.py
api:
	PYTHONPATH=src uvicorn fraud_streaming_ml.api.main:app --host 0.0.0.0 --port 8000 --reload
dashboard:
	PYTHONPATH=src streamlit run dashboards/streamlit_dashboard.py
clean:
	rm -rf __pycache__ .pytest_cache artifacts/*.joblib artifacts/*.json reports/*.json reports/*.html *.db
