"""Check the built site for broken links, outside requests and unlabeled controls.

This reads the HTML without running it. Links that a demo adds in the browser are
covered by the checks on its data.
"""

import argparse
import re
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = "https://github.com/kenchengkc/temporal-correctness"
VOID = {"br", "col", "hr", "img", "input", "link", "meta"}
NAMED = {"a", "button", "input", "select", "svg"}


@dataclass
class Element:
    tag: str
    attributes: dict[str, str]
    line: int
    parent: "Element | None"
    text: str = ""

    def lineage(self) -> Iterator["Element"]:
        node: Element | None = self
        while node:
            yield node
            node = node.parent


@dataclass
class Page(HTMLParser):
    source: str
    elements: list[Element] = field(default_factory=list)

    def __post_init__(self) -> None:
        super().__init__()
        self.open: Element | None = None
        self.feed(self.source)
        self.close()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = {name: value or "" for name, value in attrs}
        element = Element(tag, values, self.getpos()[0], self.open)
        self.elements.append(element)
        if tag not in VOID:
            self.open = element

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        parent = self.open
        self.handle_starttag(tag, attrs)
        self.open = parent

    def handle_endtag(self, tag: str) -> None:
        # Paragraphs and similar elements may omit their end tag.
        for element in self.open.lineage() if self.open else ():
            if element.tag == tag:
                self.open = element.parent
                return

    def handle_data(self, data: str) -> None:
        for element in self.open.lineage() if self.open else ():
            element.text += data

    def ids(self) -> Counter[str]:
        return Counter(e.attributes["id"] for e in self.elements if "id" in e.attributes)


def named(element: Element, page: Page) -> bool:
    attributes = element.attributes
    if attributes.get("aria-label") or element.text.strip():
        return True
    if any(e.attributes.get("aria-hidden") == "true" for e in element.lineage()):
        return element.tag == "svg"
    if element.tag in {"input", "select"}:
        labels = [e for e in page.elements if e.tag == "label"]
        return any(e.tag == "label" for e in element.lineage()) or any(
            e.attributes.get("for") == attributes.get("id", "") for e in labels
        )
    return False


def broken_link(url: str, name: str, pages: dict[str, Page]) -> bool:
    if url.startswith(REPOSITORY):
        found = re.match(r"/(?:blob|tree|raw)/main/([^#?]+)", url.removeprefix(REPOSITORY))
        return found is not None and not (ROOT / unquote(found[1])).exists()
    parts = urlsplit(url)
    if parts.scheme:
        return parts.scheme != "https"
    target = pages.get(parts.path or name)
    return target is None or bool(parts.fragment and parts.fragment not in target.ids())


def problems(directory: Path) -> list[str]:
    pages = {
        path.name: Page(path.read_text(encoding="utf-8")) for path in directory.glob("*.html")
    }
    if "index.html" not in pages:
        return [f"no index.html in {directory}"]
    found = []
    for name, page in sorted(pages.items()):
        tags = Counter(e.tag for e in page.elements)
        for tag in ("title", "main", "h1"):
            if tags[tag] != 1:
                found.append(f"{name}: expected one <{tag}>, found {tags[tag]}")
        if not any(e.tag == "html" and e.attributes.get("lang") for e in page.elements):
            found.append(f"{name}: no page language")
        found += [f"{name}: duplicate id {key!r}" for key, n in page.ids().items() if n > 1]
        for e in page.elements:
            where = f"{name}:{e.line}: <{e.tag}>"
            url = e.attributes.get("href")
            if e.tag in NAMED and not named(e, page) and (e.tag != "a" or url):
                found.append(f"{where} has no accessible name")
            if e.tag == "img" and "alt" not in e.attributes:
                found.append(f"{where} has no alt text")
            loads = (
                url if e.tag == "link" and e.attributes.get("rel") != "canonical" else None
            )
            for resource in (e.attributes.get("src"), loads):
                if resource and not resource.startswith("data:"):
                    found.append(f"{where} loads {resource}")
            if e.tag == "a" and url and broken_link(url, name, pages):
                found.append(f"{where} has a broken link to {url}")
    return found


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="output of pages.build")
    failures = problems(parser.parse_args().directory)
    print("\n".join(failures) or "Links and labels passed.")
    raise SystemExit(bool(failures))
