from lxml import html


def text(source):
    tree = html.fromstring(
        source, parser=html.HTMLParser(encoding="utf-8", huge_tree=True)
    )
    for element in tree.xpath(
        "//*[name()='ix:header' or name()='ix:hidden' or name()='script' or name()='style' or name()='head' or name()='noscript']"
    ):
        element.drop_tree()
    for node in tree.iter(
        "td", "th", "div", "p", "tr", "br", "li", "h1", "h2", "h3", "h4", "table", "hr"
    ):
        node.tail = (" | " if node.tag in ["td", "th"] else "\n") + (node.tail or "")
    return "\n".join(
        line
        for line in (" ".join(l.split()) for l in tree.text_content().splitlines())
        if line
    )
