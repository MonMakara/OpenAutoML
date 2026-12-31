"""Step 2: Unit tests for the Explainability Capability Registry."""

from sklearn.svm import SVC

from app.ml_engine.explainability.common import ExplanationMethodId
from app.ml_engine.explainability.exceptions import ExplainabilityConfigError
from app.ml_engine.explainability.registry import DEFAULT_EXPLANATION_REGISTRY
from app.ml_engine.training.classification.models import DEFAULT_MODEL_REGISTRY


def test_registry_lists_all_seven_methods_with_required_metadata() -> None:
    methods = DEFAULT_EXPLANATION_REGISTRY.list_methods()
    ids = {m["id"] for m in methods}
    assert ids == {
        ExplanationMethodId.NATIVE_IMPORTANCE.value,
        ExplanationMethodId.LINEAR_COEFFICIENTS.value,
        ExplanationMethodId.PERMUTATION_IMPORTANCE.value,
        ExplanationMethodId.SHAP.value,
        ExplanationMethodId.LIME.value,
        ExplanationMethodId.PARTIAL_DEPENDENCE.value,
        ExplanationMethodId.ICE.value,
    }
    for m in methods:
        assert m["display_name"]
        assert m["description"]
        assert m["supported_problem_types"]
        assert m["limitations"]


def test_model_compatibility_distinguishes_tree_linear_svm_and_baseline() -> None:
    rf_spec = DEFAULT_MODEL_REGISTRY.get("random_forest_classifier")
    lr_spec = DEFAULT_MODEL_REGISTRY.get("logistic_regression")
    svc_spec = DEFAULT_MODEL_REGISTRY.get("svc")
    dummy_spec = DEFAULT_MODEL_REGISTRY.get("dummy_classifier")

    rf_methods = {
        m["id"]: m
        for m in DEFAULT_EXPLANATION_REGISTRY.list_methods(
            model_spec=rf_spec, problem_type="binary_classification"
        )
    }
    assert rf_methods["native_importance"]["compatible"] is True
    assert rf_methods["linear_coefficients"]["compatible"] is False
    assert rf_methods["permutation_importance"]["compatible"] is True

    lr_methods = {
        m["id"]: m
        for m in DEFAULT_EXPLANATION_REGISTRY.list_methods(
            model_spec=lr_spec, problem_type="binary_classification"
        )
    }
    assert lr_methods["linear_coefficients"]["compatible"] is True
    assert lr_methods["native_importance"]["compatible"] is False

    # SVC with rbf kernel cannot use linear_coefficients; linear kernel can
    rbf_svc = SVC(kernel="rbf")
    lin_svc = SVC(kernel="linear")
    lin_coef_spec = DEFAULT_EXPLANATION_REGISTRY.get("linear_coefficients")
    comp_rbf, _, reasons_rbf = lin_coef_spec.check_compatibility(
        svc_spec, problem_type="binary_classification", estimator=rbf_svc
    )
    assert comp_rbf is False
    assert any("kernel='rbf'" in r for r in reasons_rbf)

    comp_lin, _, _ = lin_coef_spec.check_compatibility(
        svc_spec, problem_type="binary_classification", estimator=lin_svc
    )
    assert comp_lin is True

    # Baseline dummy models are incompatible with feature explanations
    dummy_methods = {
        m["id"]: m
        for m in DEFAULT_EXPLANATION_REGISTRY.list_methods(
            model_spec=dummy_spec, problem_type="binary_classification"
        )
    }
    assert dummy_methods["native_importance"]["compatible"] is False
    assert dummy_methods["permutation_importance"]["compatible"] is False


def test_unknown_method_raises_config_error() -> None:
    try:
        DEFAULT_EXPLANATION_REGISTRY.get("nonexistent_method")
    except ExplainabilityConfigError as exc:
        assert "Unknown" in str(exc)
    else:
        raise AssertionError("Expected ExplainabilityConfigError")
