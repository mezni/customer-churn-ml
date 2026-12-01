# Architecture Decisions

| Decision | Choice | Reason |
|---|---|---|
| Language | Python | ML ecosystem |
| ML framework | Scikit-learn | Classical ML algorithms |
| Architecture | Separate training and inference | Independent workflows |
| Development | Notebooks + Python package | Exploration vs production |
| Data processing | Pandas / NumPy | Tabular data |
| Model storage | Joblib | Serialize Scikit-learn models |
| API | FastAPI | Prediction serving |
| Testing | Pytest | Automated validation |
