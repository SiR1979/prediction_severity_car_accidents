
"""Benchmark the local prediction API under concurrent HTTP load."""

import argparse
import concurrent.futures
import json
import os
import time
from collections import Counter
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
FEATURES_PATH = ROOT / "src" / "models" / "test_features.json"
ENV_PATH = ROOT / ".env"


def load_api_key():
    """Read the API key without printing or exposing its value."""

    api_key = os.getenv("PREDICTION_API_KEY")

    if api_key:
        return api_key.strip()

    if ENV_PATH.exists():
        for line in ENV_PATH.read_text(encoding="utf-8").splitlines():
            key, separator, value = line.partition("=")

            if separator and key.strip() == "PREDICTION_API_KEY":
                return value.strip().strip('"').strip("'")

    raise RuntimeError(
        "PREDICTION_API_KEY is missing from the environment and .env."
    )


def load_payload():
    """Load the documented example feature record."""

    with FEATURES_PATH.open(encoding="utf-8") as file:
        features = json.load(file)

    if set(features) != {
        "place", "catu", "sexe", "secu1", "year_acc", "victim_age",
        "catv", "obsm", "motor", "catr", "circ", "surf", "situ",
        "vma", "jour", "mois", "lum", "dep", "com", "agg_", "int",
        "atm", "col", "lat", "long", "hour", "nb_victim",
        "nb_vehicules",
    }:
        raise ValueError("Example feature file does not match the API contract.")

    return json.dumps({"features": features}).encode("utf-8")


def check_readiness(base_url, timeout):
    """Check that the API is ready before benchmarking."""

    request = Request(
        base_url.rstrip("/") + "/health/ready",
        method="GET",
    )

    with urlopen(request, timeout=timeout) as response:
        if response.status != 200:
            raise RuntimeError(
                f"API readiness check failed: HTTP {response.status}"
            )

        json.load(response)


def send_prediction(url, body, api_key, timeout):
    """Send one prediction request and measure its response time."""

    request = Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "X-API-Key": api_key,
        },
        method="POST",
    )

    start = time.perf_counter()
    status = 0
    error_type = None

    try:
        with urlopen(request, timeout=timeout) as response:
            status = response.status
            response.read()

    except HTTPError as error:
        status = error.code
        error.read()

    except (URLError, OSError, TimeoutError) as error:
        error_type = type(error).__name__

    latency_ms = (time.perf_counter() - start) * 1000

    return latency_ms, status, error_type


def percentile(values, percentage):
    """Calculate a percentile using linear interpolation."""

    ordered = sorted(values)

    if not ordered:
        return 0.0

    position = (len(ordered) - 1) * percentage / 100
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)

    fraction = position - lower

    return (
        ordered[lower]
        + fraction * (ordered[upper] - ordered[lower])
    )


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark the local prediction API."
    )

    parser.add_argument(
        "--url",
        default="http://127.0.0.1:8000",
        help="Prediction API base URL.",
    )

    parser.add_argument(
        "--requests",
        type=int,
        default=40,
        help="Number of prediction requests.",
    )

    parser.add_argument(
        "--concurrency",
        type=int,
        default=8,
        help="Maximum number of simultaneous requests.",
    )

    parser.add_argument(
        "--timeout",
        type=float,
        default=30,
        help="HTTP timeout in seconds.",
    )

    args = parser.parse_args()

    if args.requests < 1:
        parser.error("--requests must be at least 1.")

    if args.concurrency < 1:
        parser.error("--concurrency must be at least 1.")

    if args.timeout <= 0:
        parser.error("--timeout must be positive.")

    try:
        api_key = load_api_key()
        body = load_payload()

        check_readiness(args.url, args.timeout)

    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Benchmark setup failed: {error}\n")

    endpoint = args.url.rstrip("/") + "/predict"

    print("Starting prediction API benchmark")
    print(f"Target: {endpoint}")
    print(f"Requests: {args.requests}")
    print(f"Concurrency: {args.concurrency}")

    start = time.perf_counter()

    with concurrent.futures.ThreadPoolExecutor(
        max_workers=min(args.concurrency, args.requests)
    ) as executor:

        results = list(
            executor.map(
                lambda _: send_prediction(
                    endpoint,
                    body,
                    api_key,
                    args.timeout,
                ),
                range(args.requests),
            )
        )

    total_seconds = time.perf_counter() - start

    latencies = [result[0] for result in results]

    successful = sum(
        1 for _, status, error in results
        if 200 <= status < 300 and error is None
    )

    failed = args.requests - successful

    status_counts = Counter(
        str(status) if status else f"Network error: {error}"
        for _, status, error in results
    )

    def average(values):
        return sum(values) / len(values) if values else 0.0

    print("\n" + "=" * 45)
    print("BENCHMARK RESULTS")
    print("=" * 45)

    print(f"Total requests:       {args.requests}")
    print(f"Successful:          {successful}")
    print(f"Failed:              {failed}")
    print(f"Error rate:          {failed / args.requests * 100:.2f}%")

    print("\nResponse time:")
    print(f"Average:              {average(latencies):.2f} ms")
    print(f"p50:                  {percentile(latencies, 50):.2f} ms")
    print(f"p95:                  {percentile(latencies, 95):.2f} ms")
    print(f"p99:                  {percentile(latencies, 99):.2f} ms")
    print(f"Maximum:              {max(latencies):.2f} ms")

    print("\nThroughput:")
    print(f"Total duration:       {total_seconds:.2f} seconds")
    print(f"Request throughput:   {args.requests / total_seconds:.2f} req/s")
    print(f"Successful throughput:{successful / total_seconds:.2f} req/s")

    print("\nHTTP status counts:")
    for status, count in sorted(status_counts.items()):
        print(f"{status}: {count}")

    if status_counts.get("429"):
        print(
            "\nWARNING: Rate limiting affected this benchmark. "
            "Wait for the rate-limit window to clear before repeating."
        )

    print("=" * 45)


if __name__ == "__main__":
    main()
