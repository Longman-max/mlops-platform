from prometheus_client import Counter, Histogram, Gauge

http_request_counter = Counter(
    "http_requests_total",
    "Total HTTP requests",
    ["method", "endpoint", "status"]
)

latency_histogram = Histogram(
    "request_latency_seconds",
    "HTTP request latency in seconds",
    ["method", "endpoint"]
)

prediction_score_histogram = Histogram(
    "prediction_score",
    "Histogram of model prediction scores"
)

drift_score_gauge = Gauge(
    "drift_score",
    "Data drift score computed by Evidently"
)
