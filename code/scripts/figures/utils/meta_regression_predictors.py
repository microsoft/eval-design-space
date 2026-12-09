from .analysis_filters import NAMES


def regression_names(framework):
    return [name for name in NAMES if framework != "yin" or name != "wang"]
