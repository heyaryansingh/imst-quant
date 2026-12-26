"""Author credibility, bot detection, brigade detection."""

from .pipeline import (
    compute_credibility_scores,
    detect_brigade,
    get_manipulation_risk,
    run_credibility_pipeline,
)
from .profiler import AuthorProfile, AuthorProfiler

__all__ = [
    "AuthorProfile",
    "AuthorProfiler",
    "compute_credibility_scores",
    "detect_brigade",
    "get_manipulation_risk",
    "run_credibility_pipeline",
]
