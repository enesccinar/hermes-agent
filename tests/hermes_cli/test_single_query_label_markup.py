"""A single-query prompt is printed as literal text, never parsed as Rich markup.

CTO reviewer prompts carry strings like ``[/:id]`` or ``[/plan]``; parsing them as markup
raised ``rich.errors.MarkupError: closing tag ... doesn't match any open tag`` and killed
the run before the first turn.
"""
from io import StringIO

from rich.console import Console

from hermes_cli import cli_single_query


def _console() -> Console:
    return Console(file=StringIO(), force_terminal=False, width=400)


def test_query_label_with_closing_tag_prints_literally():
    console = _console()
    label = "Review route GET /projects/[/:id] and [/plan — plan mode] [bold]x[/bold]"
    cli_single_query._print_query_label(console, label)
    out = console.file.getvalue()
    assert "[/:id]" in out
    assert "[/plan — plan mode]" in out
    assert "[bold]x[/bold]" in out


def test_query_label_keeps_its_styled_prefix():
    console = _console()
    cli_single_query._print_query_label(console, "plain prompt")
    out = console.file.getvalue()
    assert "plain prompt" in out
    assert "[bold blue]" not in out
