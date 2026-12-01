import json
from dataclasses import replace

import joblib
import numpy as np
import pytest
from ea_learning.cli import main, train
from ea_learning.dataset import Candidate
from ea_learning.evaluate import evaluate
from ea_learning.report import render
from ea_learning.tasks import BUILDERS


@pytest.fixture(scope="module")
def trained(tenant_dir, config, tmp_path_factory):
    out = tmp_path_factory.mktemp("out")
    evaluations = train(
        tenant_dir, config, list(BUILDERS), out / "models", out / "report.md", out / "mlflow"
    )
    return out, evaluations


def test_retention_follows_validation(trained):
    for evaluation in trained[1]:
        selected = evaluation.metric(evaluation.selected, "validation")
        reference = evaluation.metric(evaluation.reference, "validation")
        assert evaluation.retained == (selected < reference)
        assert evaluation.served == (
            evaluation.selected if evaluation.retained else evaluation.reference
        )


def test_a_model_that_loses_is_not_retained(source, config):
    dataset = BUILDERS["workload"](source, config)
    useless = dataset.frame.assign(useless=1e6)
    losing = replace(dataset, frame=useless, candidates=[Candidate("inutile", column="useless")])
    evaluation = evaluate("workload", losing, config)
    assert not evaluation.retained and not evaluation.confirmed
    assert evaluation.served == evaluation.reference
    text = render([evaluation], {"tenant_id": "T", "synthetic": True})
    assert "Modèle non retenu" in text and "Données synthétiques" in text


def test_a_known_relation_is_learned_and_retained(source, config):
    """Cible construite à partir des variables : le modèle appris doit battre le naïf."""
    dataset = BUILDERS["workload"](source, config)
    frame = dataset.frame
    noise = np.random.default_rng(0).normal(0, 1, len(frame))
    known = 20 + 3 * frame["target_weekday"] + 4 * frame["department_code"] + noise
    # La référence ne voit qu'une version très bruitée de la relation.
    frame = frame.assign(y=known, noisy=known + np.random.default_rng(1).normal(0, 8, len(frame)))
    controlled = replace(dataset, frame=frame, baselines=[Candidate("bruitée", column="noisy")])
    evaluation = evaluate("workload", controlled, config)
    assert evaluation.retained and evaluation.confirmed
    assert evaluation.served != "bruitée"


def test_predictions_are_out_of_sample_and_complete(trained):
    for evaluation in trained[1]:
        predictions = evaluation.predictions
        for candidate in evaluation.dataset.baselines + evaluation.dataset.candidates:
            assert np.isfinite(predictions[candidate.name]).all()
        assert set(predictions["split"]) == {"validation", "test"}
        coverage = evaluation.coverage
        assert coverage["coverage"].between(0, 1).all()
        wide = coverage.pivot(index="horizon_max", columns="level", values="mean_width")
        assert (wide[0.95] >= wide[0.8]).all()


def test_saved_model_reloads_and_card_is_honest(trained):
    out, evaluations = trained
    for evaluation in evaluations:
        folder = out / "models" / "SIM-0001" / evaluation.dataset.code
        card = json.loads((folder / "model_card.json").read_text(encoding="utf-8"))
        assert card["synthetic"] is True
        assert card["method"] == evaluation.served
        # Fichier écrit à l'instant par ce test : chargement sûr.
        saved = joblib.load(folder / "model.joblib")
        sample = evaluation.dataset.frame.tail(20)
        predicted = saved["model"].predict(sample)
        assert np.isfinite(predicted).all()
        low, high = saved["calibration"].interval(
            sample, predicted, 0.8, evaluation.dataset.non_negative
        )
        assert (low <= predicted).all() and (predicted <= high).all()


def test_mlflow_runs_are_recorded(trained):
    import mlflow

    out = trained[0]
    mlflow.set_tracking_uri(f"sqlite:///{(out / 'mlflow' / 'mlflow.db').as_posix()}")
    runs = mlflow.search_runs(search_all_experiments=True)
    assert len(runs) == 3
    assert (runs["tags.synthetic"] == "True").all()
    assert runs["metrics.test_wape"].notna().all()


def test_training_is_reproducible(source, config):
    first = evaluate("workload", BUILDERS["workload"](source, config), config)
    second = evaluate("workload", BUILDERS["workload"](source, config), config)
    np.testing.assert_allclose(
        first.predictions["LightGBM global"], second.predictions["LightGBM global"], rtol=1e-8
    )


def test_cli_reports_missing_data(tmp_path, capsys):
    root = __file__.split("packages")[0]
    code = main(
        ["train", "--data", str(tmp_path / "ABSENT"), "--config", root + "configs/learning.yaml"]
    )
    assert code == 1
    assert "Erreur" in capsys.readouterr().err
