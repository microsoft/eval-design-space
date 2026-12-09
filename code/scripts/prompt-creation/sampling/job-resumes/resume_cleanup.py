"""Prepare Yin resumes for frameworks that inject indicators outside the resume."""


def remove_name_placeholder_lines(resume: str) -> str:
    """Remove whole placeholder lines, preserving all other text and line endings."""
    return "".join(
        line for line in resume.splitlines(keepends=True) if "{name}" not in line
    )
