"""knowledge/profile.yaml -> the sectioned markdown the retriever chunks. One file holds every fact."""
from __future__ import annotations

from pathlib import Path

import yaml


def render_profile(path: Path) -> dict[str, str]:
    """{virtual file name: markdown}. File names and headings fix the chunk ids used across the app."""
    d = yaml.safe_load(path.read_text(encoding="utf-8"))
    p = d["profile"]

    def bullets(items) -> str:
        return "\n".join(f"- {x}" for x in items)

    profile = (f"# Profile: {p['name']}\n\n" + bullets([
        f"Role: {p['role']}", f"Experience: {p['experience']}", f"Location: {p['location']}",
        f"LinkedIn: {p['linkedin']}", f"GitHub: {p['github']}", f"Current portfolio site: {p['portfolio']}",
    ]) + f"\n\n## Summary\n{p['summary']}\n\n## What he is looking for (agent must not invent beyond this)\n{p['looking_for']}\n")
    experience = "# Experience\n\n" + "\n\n".join(f"## {r['title']}\n{bullets(r['points'])}" for r in d["experience"])
    experience += f"\n\n# Education\n{bullets(d['education'])}\n\n# Certifications\n{bullets(d['certifications'])}\n"
    skills = "# Technical skills\n" + bullets(f"{k}: {v}" for k, v in d["skills"].items()) + "\n"
    work = "# Projects from professional work\n\n" + "\n\n".join(
        f"## {w['name']}\n{w['description']}" for w in d["work_projects"]) + "\n"
    oss = (f"# Open-source portfolio projects (GitHub)\n{d['open_source_intro']}\n\n" + bullets(
        f"{o['name']} ({o['repo']}), {o['area']}: {o['description']}" for o in d["open_source"]) + "\n")
    return {"01-profile.md": profile, "02-experience.md": experience, "03-skills.md": skills,
            "04-work-projects.md": work, "05-open-source-portfolio.md": oss}
