import logging
from pathlib import Path

from pdhms.utils.live_logging import configure_live_logging, log_progress


def test_live_logging_writes_file_immediately(tmp_path: Path) -> None:
    log_path = tmp_path / "run.log"
    logger = configure_live_logging(log_path, stream_logs=False, level=logging.INFO)

    log_progress(
        logger,
        repeat=1,
        repeats=1,
        fold=1,
        folds=1,
        task=2,
        representation="dynamic_only",
        classifier="logistic_regression",
        stage="fit",
    )

    text = log_path.read_text(encoding="utf-8")
    assert "representation=dynamic_only" in text
    assert "stage=fit" in text
