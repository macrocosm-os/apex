import asyncio
import re

import httpx
import typer
from rich.console import Console
from rich.markdown import Markdown

from cli.utils.client import Client
from cli.utils.config import Config

console = Console()

DOCS_BASE = "https://apex.macrocosmos.ai/docs"


def _to_markdown_url(url: str) -> str:
    """Return the raw-Markdown URL for an Apex docs page.

    Every page on apex.macrocosmos.ai/docs is served as Markdown at its own URL plus ``.md``.
    Relative paths (``competitions/nist-assembly``) are resolved against ``DOCS_BASE``.
    """
    url = url.split("#", 1)[0].split("?", 1)[0].rstrip("/")
    if not url.startswith(("http://", "https://")):
        url = f"{DOCS_BASE}/{url.lstrip('/')}"
    if url == DOCS_BASE:
        url = f"{DOCS_BASE}/index"
    if not url.endswith(".md"):
        url = f"{url}.md"
    return url


# Rich's Markdown renderer silently drops raw HTML blocks, so the few HTML constructs the docs
# pages use would vanish from the terminal. Rewrite them as plain Markdown before rendering.
_FENCE_RE = re.compile(r"(^```.*?^```[^\n]*$)", re.DOTALL | re.MULTILINE)
_SUMMARY_RE = re.compile(r"<summary[^>]*>(.*?)</summary>", re.DOTALL | re.IGNORECASE)
_DETAILS_RE = re.compile(r"</?details[^>]*>", re.IGNORECASE)
_TABLE_RE = re.compile(r"<table\b[^>]*>(.*?)</table>", re.DOTALL | re.IGNORECASE)
_ROW_RE = re.compile(r"<tr\b[^>]*>(.*?)</tr>", re.DOTALL | re.IGNORECASE)
_CELL_RE = re.compile(r"<t[hd]\b[^>]*>(.*?)</t[hd]>", re.DOTALL | re.IGNORECASE)
_CODE_RE = re.compile(r"<code>(.*?)</code>", re.DOTALL | re.IGNORECASE)
_TAG_RE = re.compile(r"<[^>]+>")
_UNLABELLED_IMAGE_RE = re.compile(r"!\[\]\([^)]*\)[ \t]*")


def _inline_text(html: str) -> str:
    """Reduce inline HTML to plain text, keeping <code> as Markdown backticks."""
    text = _TAG_RE.sub("", _CODE_RE.sub(r"`\1`", html))
    return " ".join(text.split())


def _html_table_to_markdown(match: "re.Match[str]") -> str:
    rows = [
        [_inline_text(cell).replace("|", "\\|") for cell in _CELL_RE.findall(row)]
        for row in _ROW_RE.findall(match.group(1))
    ]
    rows = [row for row in rows if row]
    if not rows:
        return ""
    width = max(len(row) for row in rows)
    rows = [row + [""] * (width - len(row)) for row in rows]
    lines = ["| " + " | ".join(rows[0]) + " |", "|" + " --- |" * width]
    lines += ["| " + " | ".join(row) + " |" for row in rows[1:]]
    return "\n\n" + "\n".join(lines) + "\n\n"


def _html_to_markdown(md_text: str) -> str:
    """Convert the HTML blocks used in the docs (tables, collapsible sections) to Markdown,
    and drop unlabelled images, which only render as a bare filename in the terminal.
    Fenced code blocks are left untouched."""
    parts = _FENCE_RE.split(md_text)
    for i in range(0, len(parts), 2):  # even indices are outside code fences
        text = _TABLE_RE.sub(_html_table_to_markdown, parts[i])
        text = _SUMMARY_RE.sub(lambda m: f"\n\n**{_inline_text(m.group(1))}**\n\n", text)
        text = _DETAILS_RE.sub("", text)
        parts[i] = _UNLABELLED_IMAGE_RE.sub("", text)
    return "".join(parts)


def _render_docs_url(url: str) -> None:
    """Fetch a docs page and render it to the terminal as Markdown."""
    try:
        response = httpx.get(url, timeout=30, follow_redirects=True)
        response.raise_for_status()
    except httpx.HTTPError as e:
        console.print(f"[red]Failed to fetch documentation: {e}[/red]")
        raise typer.Exit(code=1)

    console.print(Markdown(_html_to_markdown(response.text)))


def _resolve_competition_doc_url(competition_id: int) -> str:
    """Look up a competition's ``doc_url`` from its metadata via the signed API."""
    config = Config.load_config()
    if not config.hotkey_file_path:
        console.print("[red]No hotkey file path found. Please run `apex link` to link your wallet and hotkey.[/red]")
        raise typer.Exit(code=1)

    async def _load():
        async with Client(config.hotkey_file_path, timeout=config.timeout) as client:
            return await client.list_competitions(id=competition_id, show_completed=True)

    try:
        result = asyncio.run(_load())
    except Exception as e:
        console.print(f"[red]Failed to fetch competition {competition_id}: {e}[/red]")
        raise typer.Exit(code=1)

    if not result.competitions:
        console.print(f"[yellow]Competition {competition_id} not found.[/yellow]")
        raise typer.Exit(code=1)

    doc_url = result.competitions[0].doc_url
    if not doc_url:
        console.print(f"[yellow]Competition {competition_id} has no documentation page.[/yellow]")
        raise typer.Exit(code=1)

    return doc_url


DOCS_PATHS = {
    "default": "index",
    "incentive": "incentive-mechanism",
    "faq": "support",
}


def docs(
    incentive: bool = typer.Option(False, "-i", "--incentive", help="Show incentive mechanism documentation."),
    competition_id: int = typer.Option(
        None, "-c", "--competition", help="Show the documentation page for a specific competition ID."
    ),
    faq: bool = typer.Option(False, "-f", "--faq", help="Show support and FAQs."),
) -> None:
    """Fetch and display Apex documentation from apex.macrocosmos.ai/docs (Subnet 1 overview)."""
    selected = sum([incentive, competition_id is not None, faq])
    if selected > 1:
        console.print("[red]Only one of -i, -c, or -f may be specified at a time.[/red]")
        raise typer.Exit(code=1)

    if competition_id is not None:
        url = _resolve_competition_doc_url(competition_id)
    elif incentive:
        url = _to_markdown_url(DOCS_PATHS["incentive"])
    elif faq:
        url = _to_markdown_url(DOCS_PATHS["faq"])
    else:
        url = _to_markdown_url(DOCS_PATHS["default"])

    _render_docs_url(url)

    console.print()
    console.rule("Additional documentation")
    console.print()
    console.print("[bold]Usage:[/bold] apex docs [OPTIONS]")
    console.print()
    for flag, desc in [
        ("-i, --incentive", "Show incentive mechanism documentation."),
        ("-c, --competition <ID>", "Show the documentation page for a specific competition ID."),
        ("-f, --faq", "Show support and FAQs."),
    ]:
        console.print(f"  [green]{flag:<26}[/green] {desc}")
    console.print()
