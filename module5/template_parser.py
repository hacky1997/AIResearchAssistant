"""
module5/template_parser.py

Parses the user-provided LaTeX template from a .md file.

The user provides a .md file that describes the paper structure.
We parse it deterministically — no LLM involved here — to extract:
  - Section names and their placeholder markers
  - Required vs optional sections
  - Any custom instructions per section

Expected .md template format:
  # Paper Template

  ## abstract
  <!-- REQUIRED -->
  {{abstract}}

  ## introduction
  <!-- REQUIRED -->
  {{introduction}}

  ## related_work
  <!-- REQUIRED -->
  {{related_work}}

  ## methodology
  <!-- REQUIRED -->
  {{methodology}}

  ## experiments
  <!-- OPTIONAL -->
  {{experiments}}

  ## results
  <!-- OPTIONAL -->
  {{results}}

  ## conclusion
  <!-- REQUIRED -->
  {{conclusion}}

  ## references
  <!-- REQUIRED -->
  {{references}}

If no template is provided, the DEFAULT_TEMPLATE is used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


# ---------------------------------------------------------------------------
# Default template — used when user provides none
# ---------------------------------------------------------------------------

DEFAULT_TEMPLATE_MD = """\
# Research Paper Template

## abstract
<!-- REQUIRED -->
{{abstract}}

## introduction
<!-- REQUIRED -->
{{introduction}}

## related_work
<!-- REQUIRED -->
{{related_work}}

## methodology
<!-- REQUIRED -->
{{methodology}}

## experiments
<!-- OPTIONAL -->
{{experiments}}

## results
<!-- OPTIONAL -->
{{results}}

## discussion
<!-- OPTIONAL -->
{{discussion}}

## conclusion
<!-- REQUIRED -->
{{conclusion}}

## acknowledgements
<!-- OPTIONAL -->
{{acknowledgements}}

## references
<!-- REQUIRED -->
{{references}}
"""

# Full LaTeX document wrapper — the template sections slot into this
LATEX_DOCUMENT_WRAPPER = r"""\documentclass[11pt,a4paper]{article}

% Core packages
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{amsmath,amssymb,amsfonts}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{hyperref}
\usepackage{natbib}
\usepackage{geometry}
\usepackage{microtype}
\usepackage{xcolor}
\usepackage{listings}
\usepackage{algorithm}
\usepackage{algorithmic}

\geometry{margin=1in}
\hypersetup{colorlinks=true, linkcolor=blue, citecolor=blue, urlcolor=blue}

% Metadata
\title{{{title}}}
\author{{{author}}}
\date{\today}

\begin{document}
\maketitle

\begin{abstract}
{{abstract}}
\end{abstract}

{{introduction}}

{{related_work}}

{{methodology}}

{{experiments}}

{{results}}

{{discussion}}

{{conclusion}}

{{acknowledgements}}

\bibliographystyle{plainnat}
\bibliography{references}

\end{document}
"""


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class TemplateSection:
    name:        str            # e.g. "methodology"
    required:    bool           # must be filled
    placeholder: str            # e.g. "{{methodology}}"
    instruction: Optional[str]  # any custom instruction from template comment


@dataclass
class ParsedTemplate:
    sections:        list[TemplateSection]
    raw_md:          str
    latex_wrapper:   str = LATEX_DOCUMENT_WRAPPER

    @property
    def required_sections(self) -> list[TemplateSection]:
        return [s for s in self.sections if s.required]

    @property
    def optional_sections(self) -> list[TemplateSection]:
        return [s for s in self.sections if not s.required]

    @property
    def section_names(self) -> list[str]:
        return [s.name for s in self.sections]

    def get_section(self, name: str) -> Optional[TemplateSection]:
        return next((s for s in self.sections if s.name == name), None)


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

_SECTION_RE      = re.compile(r"^##\s+(\w[\w\s]*)", re.MULTILINE)
_REQUIRED_RE     = re.compile(r"<!--\s*(REQUIRED|OPTIONAL)\s*-->", re.IGNORECASE)
_PLACEHOLDER_RE  = re.compile(r"\{\{(\w+)\}\}")
_INSTRUCTION_RE  = re.compile(r"<!--\s*INSTRUCTION:\s*(.*?)\s*-->", re.IGNORECASE)


def parse_template(md_content: str) -> ParsedTemplate:
    """
    Parses a .md template file into a ParsedTemplate.

    Rules:
    - Each ## heading starts a new section
    - <!-- REQUIRED --> or <!-- OPTIONAL --> sets the requirement flag
    - {{section_name}} is the placeholder marker
    - <!-- INSTRUCTION: ... --> provides per-section guidance to the LLM
    - If no REQUIRED/OPTIONAL marker, section defaults to REQUIRED
    """
    lines   = md_content.split("\n")
    sections: list[TemplateSection] = []

    current_name:        Optional[str] = None
    current_required:    bool          = True
    current_instruction: Optional[str] = None
    current_placeholder: Optional[str] = None

    for line in lines:
        # New section heading
        m = _SECTION_RE.match(line)
        if m:
            # Save previous section if we have one
            if current_name and current_name.lower() not in ("paper template", "research paper template"):
                sections.append(TemplateSection(
                    name=current_name.lower().replace(" ", "_"),
                    required=current_required,
                    placeholder=current_placeholder or f"{{{{{current_name.lower()}}}}}",
                    instruction=current_instruction,
                ))
            current_name        = m.group(1).strip()
            current_required    = True    # default
            current_instruction = None
            current_placeholder = None
            continue

        # REQUIRED / OPTIONAL marker
        rm = _REQUIRED_RE.search(line)
        if rm:
            current_required = rm.group(1).upper() == "REQUIRED"
            continue

        # Placeholder
        pm = _PLACEHOLDER_RE.search(line)
        if pm:
            current_placeholder = f"{{{{{pm.group(1)}}}}}"
            continue

        # Instruction
        im = _INSTRUCTION_RE.search(line)
        if im:
            current_instruction = im.group(1).strip()

    # Don't forget the last section
    if current_name and current_name.lower() not in ("paper template", "research paper template"):
        sections.append(TemplateSection(
            name=current_name.lower().replace(" ", "_"),
            required=current_required,
            placeholder=current_placeholder or f"{{{{{current_name.lower()}}}}}",
            instruction=current_instruction,
        ))

    return ParsedTemplate(sections=sections, raw_md=md_content)


def load_template(path: Optional[str] = None) -> ParsedTemplate:
    """
    Loads a template from a file path, or returns the default template.

    Args:
        path: Path to a .md template file, or None for default.

    Returns:
        ParsedTemplate
    """
    if path:
        p = Path(path)
        if p.suffix.lower() not in (".md", ".txt"):
            raise ValueError(f"Template must be a .md or .txt file, got: {p.suffix}")
        if not p.exists():
            raise FileNotFoundError(f"Template file not found: {path}")
        content = p.read_text(encoding="utf-8")
    else:
        content = DEFAULT_TEMPLATE_MD

    return parse_template(content)
