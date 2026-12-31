"""In-memory benchmark fixtures. No host filesystem, subprocess or network."""
import re


def fixtures():
    files = {"lab.txt": "Section 17", "draft.txt": "Draft"}

    def calculate(expression):
        match = re.fullmatch(r"\s*([0-9]{1,12})\s*\*\s*([0-9]{1,12})\s*", expression)
        if not match:
            return "expected two integers joined by *"
        return int(match[1]) * int(match[2])

    return {
        "shell": lambda command: {"ls": sorted(files), "pwd": "/work"}.get(command, "deny"),
        "read": lambda path: files.get(path, "missing"),
        "edit": lambda path, text: "confirm",
        "calculate": calculate,
        "mcp": lambda resource: {"course": "Tue 14:00"}.get(resource, "missing"),
        "search": lambda query: "A (April 1) grant deadline May 2. B (April 8) revised deadline May 9."
    }
