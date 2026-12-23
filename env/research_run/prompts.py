"""Export the actual text used for each judge and one supplied analyst case."""

import argparse
import json
from pathlib import Path

from research_run.analyst import assignment
from streetview_env import comparisons, verification


def render(case):
    parts = [
        "# Streetview prompts",
        "The default section comparison sends the first system message, the case and topic, then both reports and their images. Only reconciliation also receives the forecast file. Each comparison independently assigns the two reports to A and B.",
        "## Section judge",
        comparisons.INSTRUCTION,
        "## Additional paragraph with --fact-check",
        verification.FLAG.strip(),
        "## Verifier, only for flagged claims with matching records",
        verification.INSTRUCTION,
        "## First user message block for each section",
    ]
    blank = {"files": {}, "images": {}}
    for name, question in comparisons.TOPICS.items():
        messages = comparisons.prompt(case, blank, blank, {name: question})
        parts.extend(
            ["### " + name.replace("_", " ").title(), messages[1]["content"][0]["text"]]
        )
    parts.extend(["## Analyst assignment", assignment(case).rstrip()])
    return (
        "\n\n".join(
            s if s.startswith("#") or i == 1 else "~~~\n" + s + "\n~~~"
            for i, s in enumerate(parts)
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", type=Path)
    print(render(json.loads(p.parse_args().case.read_text())), end="")
