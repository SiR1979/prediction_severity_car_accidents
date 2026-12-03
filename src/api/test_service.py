
"""Check request handling, authentication, model binding and the running local API."""

import copy
import hashlib
import json
import os
import platform
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import sklearn
from fastapi.testclient import TestClient
from sklearn.ensemble import RandomForestClassifier

from src.api import service


EXAMPLE = {
    "place": 10, "catu": 3, "sexe": 1, "secu1": 0.0, "year_acc": 2021,
    "victim_age": 60, "catv": 2, "obsm": 1, "motor": 1, "catr": 3,
    "circ": 2, "surf": 1, "situ": 1, "vma": 50, "jour": 7, "mois": 12,
    "lum": 5, "dep": 77, "com": 77317, "agg_": 2, "int": 1, "atm": 0,
    "col": 6, "lat": 48.60, "long": 2.89, "hour": 17, "nb_victim": 2,
    "nb_vehicules": 1,
}

# Dedicated credentials for unit tests. Never use the real .env key here.
TEST_API_KEY = "test-key-for-unit-tests-only"

AUTH_HEADERS = {"X-API-Key": TEST_API_KEY}


def estimator_stub():
    # This test double is never fitted or saved as a model artifact.
    model = RandomForestClassifier(n_jobs=-1)
    model.feature_names_in_ = np.array(service.FEATURES)
    model.n_features_in_ = 28
    model.classes_ = np.array([0, 1])
    model.predict = Mock(return_value=np.array([1]))
    return model


class ContractTests(unittest.TestCase):

    def setUp(self):
        self.model = estimator_stub()

        loader = patch.object(
            service,
            "load_checked_model",
            return_value=(self.model, "a" * 64),
        )
        loader.start()
        self.addCleanup(loader.stop)

        self.client = TestClient(
            service.create_app(
                "unused",
                "a" * 64,
                api_key=TEST_API_KEY,
            )
        )
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)

    def test_valid_and_reordered_features(self):
        for features in (
            EXAMPLE,
            dict(reversed(list(EXAMPLE.items()))),
        ):
            response = self.client.post(
                "/predict",
                json={"features": features},
                headers=AUTH_HEADERS,
            )

            self.assertEqual(response.status_code, 200)
            self.assertEqual(
                response.json(),
                {
                    "prediction_code": 1,
                    "model_sha256": "a" * 64,
                    "contract_version": service.CONTRACT_VERSION,
                },
            )

            frame = self.model.predict.call_args.args[0]
            self.assertEqual(tuple(frame.columns), service.FEATURES)
            self.assertEqual(
                frame.iloc[0].tolist(),
                [float(EXAMPLE[k]) for k in service.FEATURES],
            )

    def test_invalid_structure_and_types(self):
        invalid = [
            [],
            {},
            {"features": []},
            {"features": EXAMPLE, "extra": 1},
        ]

        missing = dict(EXAMPLE)
        missing.pop("place")

        invalid.extend([
            {"features": missing},
            {"features": dict(EXAMPLE, unknown=1)},
        ])

        for value in (None, True, "1", [], {}, 1.5, 10**100):
            invalid.append({
                "features": dict(EXAMPLE, place=value)
            })

        for payload in invalid:
            with self.subTest(payload=repr(payload)[:60]):
                response = self.client.post(
                    "/predict",
                    json=payload,
                    headers=AUTH_HEADERS,
                )
                self.assertEqual(response.status_code, 422)

        self.model.predict.assert_not_called()

    def test_json_errors_and_duplicates(self):
        valid = json.dumps({"features": EXAMPLE})

        cases = [
            ("{", 400),
            (b"\xff", 400),
            (
                valid.replace(
                    '"place": 10',
                    '"place": 10, "place": 10',
                ),
                422,
            ),
            ('{"features": {}, "features": {}}', 422),
            (
                valid.replace('"place": 10', '"place": NaN'),
                400,
            ),
            (
                valid.replace('"place": 10', '"place": 1e400'),
                422,
            ),
        ]

        for body, expected_code in cases:
            with self.subTest(expected_code=expected_code):
                response = self.client.post(
                    "/predict",
                    content=body,
                    headers={
                        "Content-Type": "application/json",
                        **AUTH_HEADERS,
                    },
                )
                self.assertEqual(response.status_code, expected_code)

        self.model.predict.assert_not_called()

    def test_media_type_and_size(self):
        # Authentication is valid, but Content-Type is missing.
        response = self.client.post(
            "/predict",
            content="{}",
            headers=AUTH_HEADERS,
        )
        self.assertEqual(response.status_code, 415)

        # The existing 16 KiB request limit must still work.
        response = self.client.post(
            "/predict",
            content=" " * (service.MAX_BODY_BYTES + 1),
            headers={
                "Content-Type": "application/json",
                **AUTH_HEADERS,
            },
        )
        self.assertEqual(response.status_code, 413)

        self.model.predict.assert_not_called()

    def test_prediction_requires_api_key(self):
        # Request without an API key.
        missing = self.client.post(
            "/predict",
            json={"features": EXAMPLE},
        )
        self.assertEqual(missing.status_code, 401)

        # Request with an incorrect API key.
        invalid = self.client.post(
            "/predict",
            json={"features": EXAMPLE},
            headers={"X-API-Key": "wrong-test-key"},
        )
        self.assertEqual(invalid.status_code, 401)

        self.model.predict.assert_not_called()

    def test_api_key_is_required_at_startup(self):
        # Explicitly inject an empty key, regardless of the host environment.
        app = service.create_app(
            "unused",
            "a" * 64,
            api_key="",
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "PREDICTION_API_KEY is required",
        ):
            with TestClient(app):
                pass
    def test_rate_limit_rejects_excess_requests(self):
        app = service.create_app(
            "unused",
            "a" * 64,
            api_key=TEST_API_KEY,
            rate_limit_requests=2,
            rate_limit_window_seconds=60,
        )

        with TestClient(app) as client:
            # First request: allowed.
            first = client.post(
                "/predict",
                json={"features": EXAMPLE},
                headers=AUTH_HEADERS,
            )

            # Second request: allowed.
            second = client.post(
                "/predict",
                json={"features": EXAMPLE},
                headers=AUTH_HEADERS,
            )

            # Third request: rejected.
            third = client.post(
                "/predict",
                json={"features": EXAMPLE},
                headers=AUTH_HEADERS,
            )

        self.assertEqual(first.status_code, 200)
        self.assertEqual(second.status_code, 200)
        self.assertEqual(third.status_code, 429)

        self.assertIn("Retry-After", third.headers)
        self.assertEqual(
            third.json()["detail"],
            "Rate limit exceeded. Please try again later.",
        )
    def test_health(self):
        # Health endpoints remain accessible without authentication.
        self.assertEqual(
            self.client.get("/health/live").status_code,
            200,
        )

        ready = self.client.get("/health/ready")
        self.assertEqual(ready.status_code, 200)
        self.assertEqual(ready.json()["model_sha256"], "a" * 64)

    def test_failed_model_is_unavailable(self):
        with patch.object(
            service,
            "load_checked_model",
            side_effect=ValueError("invalid"),
        ):
            app = service.create_app(
                "unused",
                "b" * 64,
                api_key=TEST_API_KEY,
            )

            with TestClient(app) as client:
                self.assertEqual(
                    client.get("/health/live").status_code,
                    200,
                )
                self.assertEqual(
                    client.get("/health/ready").status_code,
                    503,
                )

                response = client.post(
                    "/predict",
                    json={"features": EXAMPLE},
                    headers=AUTH_HEADERS,
                )
                self.assertEqual(response.status_code, 503)


class ModelBindingTests(unittest.TestCase):

    def test_identity_before_deserialization_and_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test-bytes.bin"
            path.write_bytes(b"non-model test bytes")

            digest = hashlib.sha256(path.read_bytes()).hexdigest()

            with patch.object(service.joblib, "load") as loader:

                with self.assertRaises(ValueError):
                    service.load_checked_model(
                        str(path),
                        "0" * 64,
                    )

                loader.assert_not_called()

                with self.assertRaises(FileNotFoundError):
                    service.load_checked_model(
                        str(path) + ".missing",
                        digest,
                    )

                loader.assert_not_called()

                model = estimator_stub()
                loader.return_value = model

                self.assertEqual(
                    service.load_checked_model(str(path), digest)[1],
                    digest,
                )

                for attribute, value in (
                    ("feature_names_in_", np.array(service.FEATURES[::-1])),
                    ("n_features_in_", 27),
                    ("classes_", np.array([1, 2])),
                ):
                    altered = copy.copy(model)
                    setattr(altered, attribute, value)
                    loader.return_value = altered

                    with self.assertRaises(ValueError):
                        service.load_checked_model(str(path), digest)

                loader.return_value = {}

                with self.assertRaises(ValueError):
                    service.load_checked_model(str(path), digest)


@unittest.skipUnless(
    os.getenv("RUN_LIVE_TESTS") == "1",
    "Actual model/container required",
)
class LiveArtifactTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.api_key = os.getenv("PREDICTION_API_KEY")

        if not cls.api_key:
            raise RuntimeError(
                "PREDICTION_API_KEY is required for live API tests."
            )

        cls.model, cls.digest = service.load_checked_model(
            os.environ["MODEL_PATH"],
            os.environ["MODEL_SHA256"],
        )

    def request(self, path, body=None):
        data = None if body is None else json.dumps(body).encode()

        headers = {}

        if body is not None:
            headers["Content-Type"] = "application/json"

        # Only prediction requests require an API key.
        if path == "/predict":
            headers[service.API_KEY_HEADER] = self.api_key

        request = urllib.request.Request(
            "http://127.0.0.1:8000" + path,
            data=data,
            headers=headers,
        )

        try:
            response = urllib.request.urlopen(request, timeout=30)
        except urllib.error.HTTPError as error:
            response = error

        with response:
            return response.status, json.load(response)

    def test_runtime_and_live_model_prediction(self):
        self.assertEqual(sklearn.__version__, "1.7.2")
        self.assertEqual(self.model.random_state, None)

        status, ready = self.request("/health/ready")

        self.assertEqual(status, 200)
        self.assertEqual(ready["model_sha256"], self.digest)

        expected = int(
            self.model.predict(
                service.parse_features(
                    json.dumps({"features": EXAMPLE}).encode()
                )
            )[0]
        )

        for features in (
            EXAMPLE,
            dict(reversed(list(EXAMPLE.items()))),
        ):
            status, result = self.request(
                "/predict",
                {"features": features},
            )

            self.assertEqual(status, 200)
            self.assertEqual(
                result,
                {
                    "prediction_code": expected,
                    "model_sha256": self.digest,
                    "contract_version": service.CONTRACT_VERSION,
                },
            )

        print(json.dumps({
            "python": platform.python_version(),
            "sklearn": sklearn.__version__,
            "model_sha256": self.digest,
            "example_prediction_code": expected,
        }))

    def test_live_invalid_input(self):
        status, _ = self.request(
            "/predict",
            {"features": dict(EXAMPLE, place=True)},
        )
        self.assertEqual(status, 422)

    def test_live_prediction_rejects_missing_api_key(self):
        request = urllib.request.Request(
            "http://127.0.0.1:8000/predict",
            data=json.dumps({"features": EXAMPLE}).encode(),
            headers={"Content-Type": "application/json"},
        )

        try:
            urllib.request.urlopen(request, timeout=30)
        except urllib.error.HTTPError as error:
            self.assertEqual(error.code, 401)
        else:
            self.fail("Prediction endpoint accepted a request without an API key.")


if __name__ == "__main__":
    unittest.main(verbosity=2)
