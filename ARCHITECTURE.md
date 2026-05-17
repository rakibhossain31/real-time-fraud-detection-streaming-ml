# Architecture

1. Transactions are generated or received from a source system.
2. A producer publishes each transaction to Redis Streams.
3. A consumer reads the stream and scores each transaction.
4. Feature engineering converts raw fields into model features.
5. The model returns fraud probability.
6. The decision layer converts probability into business action.
7. SQLite stores predictions, alerts, model metadata, and analyst feedback.
8. Monitoring scripts compare reference and current data for drift.
9. Streamlit displays operational dashboards.
10. Feedback can be used to create future labeled retraining datasets.
