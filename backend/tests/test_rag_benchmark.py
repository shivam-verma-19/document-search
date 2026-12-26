from scripts.rag_benchmark import run_benchmark


def test_offline_rag_benchmark_meets_quality_thresholds():
    report = run_benchmark()

    assert not report["failures"], (
        f"RAG benchmark failed: {report['metrics']} "
        f"(thresholds={report['thresholds']})"
    )
