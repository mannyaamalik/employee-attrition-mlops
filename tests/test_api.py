"""
tests/test_api.py
=================
Integration tests for api/main.py using FastAPI's TestClient (Starlette).

The model is loaded from disk (``models/best_model.pkl``) once for the whole
test session via a module-scoped fixture so the tests are fast.

Run:
    pytest tests/test_api.py -v
"""

from __future__ import annotations

import pytest
from starlette.testclient import TestClient


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def client():
    """Create a TestClient that shares one lifespan (one model load)."""
    from api.main import app
    with TestClient(app) as c:
        yield c


# Valid minimal payload — only the 11 required fields
VALID_EMPLOYEE: dict = {
    "Age":                35,
    "MonthlyIncome":      6500,
    "OverTime":           "No",
    "JobSatisfaction":    3,
    "YearsAtCompany":     5,
    "JobRole":            "Research Scientist",
    "WorkLifeBalance":    3,
    "JobLevel":           2,
    "NumCompaniesWorked": 2,
    "DistanceFromHome":   8,
    "Gender":             "Male",
}

# High-risk profile (young, overtime, low satisfaction, sales rep)
HIGH_RISK_EMPLOYEE: dict = {
    "Age":                23,
    "MonthlyIncome":      2100,
    "OverTime":           "Yes",
    "JobSatisfaction":    1,
    "YearsAtCompany":     1,
    "JobRole":            "Sales Representative",
    "WorkLifeBalance":    1,
    "JobLevel":           1,
    "NumCompaniesWorked": 7,
    "DistanceFromHome":   28,
    "Gender":             "Female",
}

# Low-risk profile (senior, no overtime, high satisfaction)
LOW_RISK_EMPLOYEE: dict = {
    "Age":                52,
    "MonthlyIncome":      18000,
    "OverTime":           "No",
    "JobSatisfaction":    4,
    "YearsAtCompany":     20,
    "JobRole":            "Research Director",
    "WorkLifeBalance":    4,
    "JobLevel":           5,
    "NumCompaniesWorked": 1,
    "DistanceFromHome":   2,
    "Gender":             "Male",
}


# ---------------------------------------------------------------------------
# GET /health
# ---------------------------------------------------------------------------

class TestHealthEndpoint:
    """Tests for GET /health."""

    def test_returns_200(self, client: TestClient) -> None:
        response = client.get("/health")
        assert response.status_code == 200

    def test_body_has_status_key(self, client: TestClient) -> None:
        body = client.get("/health").json()
        assert "status" in body

    def test_model_ready_true(self, client: TestClient) -> None:
        """model_ready must be True when best_model.pkl exists on disk."""
        body = client.get("/health").json()
        assert body["model_ready"] is True

    def test_status_ok_when_model_loaded(self, client: TestClient) -> None:
        body = client.get("/health").json()
        assert body["status"] == "ok"

    def test_version_field_present(self, client: TestClient) -> None:
        body = client.get("/health").json()
        assert "version" in body
        assert isinstance(body["version"], str)


# ---------------------------------------------------------------------------
# GET /model-info
# ---------------------------------------------------------------------------

class TestModelInfoEndpoint:
    """Tests for GET /model-info."""

    def test_returns_200(self, client: TestClient) -> None:
        assert client.get("/model-info").status_code == 200

    def test_contains_model_type(self, client: TestClient) -> None:
        body = client.get("/model-info").json()
        assert "model_type" in body
        assert isinstance(body["model_type"], str)
        assert len(body["model_type"]) > 0

    def test_contains_risk_thresholds(self, client: TestClient) -> None:
        body = client.get("/model-info").json()
        assert "risk_thresholds" in body
        thresholds = body["risk_thresholds"]
        assert "low_threshold" in thresholds
        assert "high_threshold" in thresholds

    def test_risk_thresholds_values(self, client: TestClient) -> None:
        """Low threshold must be less than high threshold."""
        thresholds = client.get("/model-info").json()["risk_thresholds"]
        assert thresholds["low_threshold"] < thresholds["high_threshold"]

    def test_registered_model_name_present(self, client: TestClient) -> None:
        body = client.get("/model-info").json()
        assert "registered_model_name" in body


# ---------------------------------------------------------------------------
# POST /predict — valid input
# ---------------------------------------------------------------------------

class TestPredictValid:
    """Happy-path tests for POST /predict."""

    def test_returns_200(self, client: TestClient) -> None:
        response = client.post("/predict", json=VALID_EMPLOYEE)
        assert response.status_code == 200

    def test_prediction_is_binary(self, client: TestClient) -> None:
        body = client.post("/predict", json=VALID_EMPLOYEE).json()
        assert body["prediction"] in (0, 1)

    def test_leave_probability_in_range(self, client: TestClient) -> None:
        body = client.post("/predict", json=VALID_EMPLOYEE).json()
        assert 0.0 <= body["leave_probability"] <= 1.0

    def test_stay_probability_in_range(self, client: TestClient) -> None:
        body = client.post("/predict", json=VALID_EMPLOYEE).json()
        assert 0.0 <= body["stay_probability"] <= 1.0

    def test_probabilities_sum_to_one(self, client: TestClient) -> None:
        body = client.post("/predict", json=VALID_EMPLOYEE).json()
        total = round(body["leave_probability"] + body["stay_probability"], 4)
        assert total == 1.0, f"Probabilities sum to {total}, expected 1.0"

    def test_risk_level_is_valid(self, client: TestClient) -> None:
        body = client.post("/predict", json=VALID_EMPLOYEE).json()
        assert body["risk_level"] in ("Low", "Medium", "High")

    def test_outcome_matches_prediction(self, client: TestClient) -> None:
        body = client.post("/predict", json=VALID_EMPLOYEE).json()
        expected = "Leave" if body["prediction"] == 1 else "Stay"
        assert body["outcome"] == expected

    def test_leave_percent_is_string_with_percent_sign(self, client: TestClient) -> None:
        body = client.post("/predict", json=VALID_EMPLOYEE).json()
        assert isinstance(body["leave_percent"], str)
        assert "%" in body["leave_percent"]

    def test_stay_percent_is_string_with_percent_sign(self, client: TestClient) -> None:
        body = client.post("/predict", json=VALID_EMPLOYEE).json()
        assert isinstance(body["stay_percent"], str)
        assert "%" in body["stay_percent"]

    def test_all_optional_fields_accepted(self, client: TestClient) -> None:
        """Sending all 30 features (not just the 11 required) must still return 200."""
        full_employee = {
            **VALID_EMPLOYEE,
            "DailyRate": 800, "Education": 3, "EnvironmentSatisfaction": 3,
            "HourlyRate": 65, "JobInvolvement": 3, "MonthlyRate": 14000,
            "PercentSalaryHike": 15, "PerformanceRating": 3,
            "RelationshipSatisfaction": 3, "StockOptionLevel": 1,
            "TotalWorkingYears": 8, "TrainingTimesLastYear": 3,
            "YearsInCurrentRole": 3, "YearsSinceLastPromotion": 2,
            "YearsWithCurrManager": 3, "BusinessTravel": "Travel_Rarely",
            "Department": "Research & Development",
            "EducationField": "Life Sciences", "MaritalStatus": "Single",
        }
        response = client.post("/predict", json=full_employee)
        assert response.status_code == 200

    def test_high_risk_profile_has_higher_leave_proba(self, client: TestClient) -> None:
        """High-risk employee should have a higher leave probability than the low-risk one."""
        high_body = client.post("/predict", json=HIGH_RISK_EMPLOYEE).json()
        low_body  = client.post("/predict", json=LOW_RISK_EMPLOYEE).json()
        assert high_body["leave_probability"] > low_body["leave_probability"], (
            f"Expected high-risk ({high_body['leave_probability']:.3f}) > "
            f"low-risk ({low_body['leave_probability']:.3f})"
        )


# ---------------------------------------------------------------------------
# POST /predict — invalid input
# ---------------------------------------------------------------------------

class TestPredictInvalid:
    """Validation and error-handling tests for POST /predict."""

    def test_empty_body_returns_422(self, client: TestClient) -> None:
        """Missing all required fields must return 422 Unprocessable Entity."""
        response = client.post("/predict", json={})
        assert response.status_code == 422

    def test_missing_required_field_returns_422(self, client: TestClient) -> None:
        """Omitting 'Age' (a required field) must return 422."""
        payload = {k: v for k, v in VALID_EMPLOYEE.items() if k != "Age"}
        response = client.post("/predict", json=payload)
        assert response.status_code == 422

    def test_age_below_minimum_returns_422(self, client: TestClient) -> None:
        payload = {**VALID_EMPLOYEE, "Age": 5}
        response = client.post("/predict", json=payload)
        assert response.status_code == 422

    def test_age_above_maximum_returns_422(self, client: TestClient) -> None:
        payload = {**VALID_EMPLOYEE, "Age": 200}
        response = client.post("/predict", json=payload)
        assert response.status_code == 422

    def test_invalid_overtime_value_returns_422(self, client: TestClient) -> None:
        """'OverTime' must be 'Yes' or 'No' (Literal)."""
        payload = {**VALID_EMPLOYEE, "OverTime": "Sometimes"}
        response = client.post("/predict", json=payload)
        assert response.status_code == 422

    def test_invalid_job_role_returns_422(self, client: TestClient) -> None:
        payload = {**VALID_EMPLOYEE, "JobRole": "Astronaut"}
        response = client.post("/predict", json=payload)
        assert response.status_code == 422

    def test_monthly_income_below_minimum_returns_422(self, client: TestClient) -> None:
        payload = {**VALID_EMPLOYEE, "MonthlyIncome": 0}
        response = client.post("/predict", json=payload)
        assert response.status_code == 422

    def test_non_integer_age_returns_422(self, client: TestClient) -> None:
        payload = {**VALID_EMPLOYEE, "Age": "thirty-five"}
        response = client.post("/predict", json=payload)
        assert response.status_code == 422

    def test_error_response_has_detail_key(self, client: TestClient) -> None:
        """422 responses from FastAPI must include a 'detail' key."""
        response = client.post("/predict", json={})
        body = response.json()
        assert "detail" in body


# ---------------------------------------------------------------------------
# POST /predict/batch
# ---------------------------------------------------------------------------

class TestPredictBatch:
    """Tests for POST /predict/batch."""

    def test_empty_list_returns_empty_list(self, client: TestClient) -> None:
        response = client.post("/predict/batch", json=[])
        assert response.status_code == 200
        assert response.json() == []

    def test_single_item_returns_list_of_one(self, client: TestClient) -> None:
        response = client.post("/predict/batch", json=[VALID_EMPLOYEE])
        assert response.status_code == 200
        assert len(response.json()) == 1

    def test_multiple_items_returns_correct_count(self, client: TestClient) -> None:
        payload = [VALID_EMPLOYEE, HIGH_RISK_EMPLOYEE, LOW_RISK_EMPLOYEE]
        response = client.post("/predict/batch", json=payload)
        assert response.status_code == 200
        assert len(response.json()) == 3

    def test_each_result_has_required_keys(self, client: TestClient) -> None:
        response = client.post("/predict/batch", json=[VALID_EMPLOYEE])
        result = response.json()[0]
        for key in ("prediction", "outcome", "leave_probability", "stay_probability",
                    "leave_percent", "stay_percent", "risk_level"):
            assert key in result, f"Key '{key}' missing from batch result"

    def test_all_probabilities_valid(self, client: TestClient) -> None:
        payload  = [VALID_EMPLOYEE, HIGH_RISK_EMPLOYEE]
        response = client.post("/predict/batch", json=payload)
        for result in response.json():
            assert 0.0 <= result["leave_probability"] <= 1.0
            assert 0.0 <= result["stay_probability"]  <= 1.0

    def test_invalid_item_in_batch_returns_422(self, client: TestClient) -> None:
        """A batch containing one invalid item must return 422 for the whole request."""
        bad_payload = [VALID_EMPLOYEE, {"Age": "bad", "MonthlyIncome": -99}]
        response = client.post("/predict/batch", json=bad_payload)
        assert response.status_code == 422

    def test_batch_and_single_agree(self, client: TestClient) -> None:
        """Single and batch endpoints must return identical predictions for the same input."""
        single  = client.post("/predict",       json=VALID_EMPLOYEE).json()
        batch   = client.post("/predict/batch", json=[VALID_EMPLOYEE]).json()[0]
        assert single["prediction"]        == batch["prediction"]
        assert single["risk_level"]        == batch["risk_level"]
        assert single["leave_probability"] == batch["leave_probability"]
