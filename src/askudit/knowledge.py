"""Knowledge base loading: heading-aware chunking of knowledge/profile.yaml plus sibling project READMEs."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from .profile import render_profile

_BULLET_LABEL = re.compile(r"^-\s+(?P<label>[^:(]{2,60}?)\s*(?:\((?P<dir>[\w.-]+)\)\s*)?[,:]\s*(?P<body>.+)$")


@dataclass(frozen=True)
class Chunk:
    id: str
    title: str
    text: str
    source: str  # file name or project dir
    kind: str = "kb"  # kb | project_readme
    url: str | None = None
    meta: dict = field(default_factory=dict, compare=False, hash=False)

    @property
    def label(self) -> str:
        """Short human label for source pills, e.g. 'Reyna Solutions' or 'Mori AI'."""
        section = self.meta.get("label") or self.meta.get("section") or self.title
        if self.id.startswith("02-experience") and ":" in section:
            company = re.split(r",|\(", section.split(":", 1)[1])[0].strip()
            return re.sub(r"\s+(Pvt\.?\s*Ltd\.?|Technologies.*)$", "", company)
        if self.id.startswith("03-skills"):
            return f"Skills: {section}"
        if self.id.startswith("01-profile"):
            return "Profile"
        if self.kind == "project_readme":
            return self.title.split("›", 1)[-1].split(":")[0].strip() + " (README)"
        return re.sub(r"\s*\([^)]*\)\s*$", "", section.split(":")[0]).strip()

    def as_source(self) -> dict:
        out = {"id": self.id, "title": self.title, "label": self.label, "kind": self.kind}
        if self.url:
            out["url"] = self.url
        return out


def _labelled(bullet: str) -> bool:
    m = _BULLET_LABEL.match(bullet)
    if not m:
        return False
    return len(m.group("label").split()) <= 5 and (bool(m.group("dir")) or ":" in bullet[: len(m.group("label")) + 4])


def slugify(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return s[:48] or "section"


def _split_sections(md: str) -> list[tuple[list[str], list[str]]]:
    """Split markdown into (heading_path, body_lines) at # and ## headings."""
    sections: list[tuple[list[str], list[str]]] = []
    path: list[str] = []
    body: list[str] = []

    def flush():
        if path and any(line.strip() for line in body):
            sections.append((list(path), list(body)))

    for line in md.splitlines():
        m = re.match(r"^(#{1,2})\s+(.*)$", line)
        if m:
            flush()
            level = len(m.group(1))
            title = m.group(2).strip()
            path = [title] if level == 1 else (path[:1] + [title])
            body = []
        else:
            body.append(line)
    flush()
    return sections


def chunk_markdown(md: str, source: str) -> list[Chunk]:
    stem = Path(source).stem
    chunks: list[Chunk] = []
    seen: set[str] = set()
    for path, body in _split_sections(md):
        lines = [line.rstrip() for line in body if line.strip()]
        bullets = [line for line in lines if line.startswith("- ")]
        title = " › ".join(path)
        # Long all-bullet sections (skills, project lists, profile facts) are split per bullet so
        # retrieval can return a precise fact instead of a wall of text.
        labelled = [b for b in bullets if _labelled(b)]
        if len(bullets) >= 5 and len(labelled) >= 0.8 * len(bullets) and len(bullets) >= 0.6 * len(lines):
            preface = [line for line in lines if not line.startswith("- ")]
            if preface:
                pid = f"{stem}#{slugify(path[-1])}"
                seen.add(pid)
                chunks.append(Chunk(id=pid, title=title, text="\n".join(preface), source=source, meta={"section": path[-1]}))
            for b in bullets:
                m = _BULLET_LABEL.match(b)
                label = (m.group("label") if m else b[2:40]).strip()
                cid = f"{stem}#{slugify(label)}"
                if cid in seen:
                    continue
                seen.add(cid)
                meta = {"label": label, "section": path[-1]}
                if m and m.group("dir"):
                    meta["dir"] = m.group("dir")
                text = b[2:].strip()
                chunks.append(Chunk(id=cid, title=f"{path[-1]} › {label}", text=text, source=source, meta=meta))
            continue
        cid = f"{stem}#{slugify(path[-1])}"
        if cid in seen:
            cid = f"{cid}-{len(seen)}"
        seen.add(cid)
        chunks.append(
            Chunk(id=cid, title=title, text="\n".join(lines), source=source, meta={"section": path[-1], "path": path})
        )
    return chunks


def summarise_readme(text: str, max_lines: int = 60, max_chars: int = 900) -> tuple[str, str]:
    """Return (title, summary) from the first ~60 lines of a README, skipping badges, HTML and code."""
    title = ""
    kept: list[str] = []
    in_code = False
    for line in text.splitlines()[:max_lines]:
        s = line.strip()
        if s.startswith("```"):
            in_code = not in_code
            continue
        if in_code or not s:
            continue
        if s.startswith(("[![", "![", "<", "|", "---", "> [!")):
            continue
        if s.startswith("#"):
            heading = s.lstrip("#").strip()
            if not title:
                title = heading
            continue
        s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)  # drop link targets
        s = re.sub(r"[*_`]", "", s)
        kept.append(s)
        if sum(len(k) for k in kept) > max_chars:
            break
    title = re.sub(r"[^\w\s:&.,()'+/-]", "", title).strip()
    summary = " ".join(kept)
    if len(summary) > max_chars:
        summary = summary[:max_chars].rsplit(" ", 1)[0] + "…"
    return title, summary


def load_project_readmes(projects_dir: Path, exclude: str = "ask-udit", github_url: str = "",
                         allowed: set[str] | None = None) -> list[Chunk]:
    """Ingest sibling project READMEs: only real projects (listed in the KB or shipping a pyproject.toml)."""
    chunks: list[Chunk] = []
    if not projects_dir.is_dir():
        return chunks
    for readme in sorted(projects_dir.glob("*/README.md")):
        repo = readme.parent.name
        if repo == exclude or repo.startswith("."):
            continue
        if allowed is not None and repo not in allowed and not (readme.parent / "pyproject.toml").exists():
            continue
        try:
            title, summary = summarise_readme(readme.read_text(encoding="utf-8", errors="ignore"))
        except OSError:
            continue
        if not summary:
            continue
        url = f"{github_url}/{repo}" if github_url else None
        chunks.append(
            Chunk(
                id=f"project:{repo}",
                title=f"Open-source project › {title or repo}",
                text=summary,
                source=repo,
                kind="project_readme",
                url=url,
                meta={"dir": repo, "label": title or repo},
            )
        )
    return chunks


@dataclass
class KnowledgeBase:
    chunks: list[Chunk]
    raw_docs: dict[str, str]

    @classmethod
    def load(
        cls,
        knowledge_dir: Path,
        projects_dir: Path | None = None,
        ingest_readmes: bool = True,
        github_url: str = "",
    ) -> KnowledgeBase:
        raw: dict[str, str] = {}
        chunks: list[Chunk] = []
        for name, text in render_profile(knowledge_dir / "profile.yaml").items():
            raw[name] = text
            chunks.extend(chunk_markdown(text, name))
        if ingest_readmes and projects_dir is not None:
            listed = {c.meta["dir"] for c in chunks if c.meta.get("dir")}
            chunks.extend(load_project_readmes(projects_dir, github_url=github_url, allowed=listed))
        return cls(chunks=chunks, raw_docs=raw)

    def by_id(self, cid: str) -> Chunk | None:
        return next((c for c in self.chunks if c.id == cid), None)

    @property
    def full_text(self) -> str:
        return "\n\n".join(f"{c.title}\n{c.text}" for c in self.chunks)

    def core_overview(self) -> str:
        """Compact profile for the system prompt: who, where, skills, and project names. Project detail reaches the
        model through per-question retrieval, which keeps each request small enough for free-tier token limits."""
        core = [c for c in self.chunks if c.id.startswith(("01-profile", "02-experience", "03-skills"))]
        names = [c.meta.get("label") or c.meta.get("section") or c.title for c in self.chunks
                 if c.id.startswith(("04-work-projects#", "05-open-source-portfolio#")) and (c.meta.get("label") or c.meta.get("section"))]
        parts = [f"{c.title}\n{c.text}" for c in core]
        parts.append("Projects (use search_knowledge or get_project for details): " + "; ".join(dict.fromkeys(names)))
        return "\n\n".join(parts)

    def overview(self) -> str:
        """Byte-stable rendering of the whole KB for the cached system prompt (sorted, no timestamps)."""
        parts = []
        for c in self.chunks:
            parts.append(f"[{c.id}] {c.title}\n{c.text}")
        return "\n\n".join(parts)
