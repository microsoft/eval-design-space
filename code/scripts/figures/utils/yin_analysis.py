from .analysis_filters import filter_job_bundles, job_bundles_for_framework


def filter_yin_jobs(frame):
    return filter_job_bundles(frame, "yin")
