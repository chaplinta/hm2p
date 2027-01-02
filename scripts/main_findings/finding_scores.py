"""Order, category, confidence and interest of the key findings, and their table on the page.

The scores are judgements, not statistics. They were given by Claude on 2 January 2027 from the
evidence on the page and are to be revised when a finding or its evidence changes. A finding is
recognised by its title, so :func:`join` stops the build when a title changes, when a finding
has no score and when a score has no finding.
"""

# ruff: noqa: E501  (sentences for the page)

from __future__ import annotations

from html import escape
from typing import NamedTuple

CATEGORIES = ("behaviour", "neural", "both", "misc")


class Score(NamedTuple):
    """One key finding as it is scored; its place in :data:`SCORES` is its order.

    ``confidence``: how sure it is that the title is right and would be found again in new
    recordings. ``interest``: how much it would tell about retrosplenial cortex or the two cell
    types if it is right. Both 0 to 10, each with its reason.
    """

    title: str
    category: str
    confidence: int
    confidence_why: str
    interest: int
    interest_why: str


# What the cells are, what the mice do, activity, tuning, junctions, structure of the activity,
# and last the comparison of the cell types.
SCORES = (
    Score(
        "Both groups were injected in the same area",
        "misc",
        8,
        "Every measurable site is in RSPd; few Penk⁻CamKII+ mice.",
        2,
        "A condition for comparing the groups, not a result about the cortex.",
    ),
    Score(
        "In slices, Penk+ cells fire more and faster than their neighbours",
        "misc",
        5,
        "All but one mouse gave a single cell type, and that one mouse gave few cells.",
        8,
        "The strongest sign so far that Penk+ neurons differ physiologically.",
    ),
    Score(
        "No difference in shape between Penk+ cells and their neighbours",
        "misc",
        4,
        "Few cells, dendrites cut short by the scans, and one measure close to a difference.",
        3,
        "Would matter mainly if a difference were found.",
    ),
    Score(
        "Mice explore the maze almost like a random walk that avoids turning back",
        "behaviour",
        8,
        "Thousands of junction passes, and every mouse avoids the way back; the measures were chosen on these data.",
        5,
        "Says which choices there are for the neurons to reflect.",
    ),
    Score(
        "Mice slow down as a recording goes on",
        "behaviour",
        9,
        "A large change in nearly every mouse.",
        2,
        "Expected; matters as a confound of time within a recording.",
    ),
    Score(
        "Mice are more active and peek more for about 20 s after the lights come on",
        "behaviour",
        6,
        "Peeks change in nearly every mouse, stillness less clearly; one of many measures.",
        4,
        "A short response to the switch; matters when activity is compared between light and dark.",
    ),
    Score(
        "With the lights on, mice leave the right side of the maze more often",
        "behaviour",
        7,
        "A large effect in every mouse and every orientation of the maze, but not predicted.",
        6,
        "The clearest sign that vision guides their choices; what they see there is not known.",
    ),
    Score(
        "Head direction and place are only partly separable in this maze",
        "behaviour",
        8,
        "Follows from the geometry of the corridors and is measured in every recording.",
        5,
        "Limits what every tuning result on this page can mean.",
    ),
    Score(
        "Cells are more active when the mouse moves",
        "both",
        9,
        "Large, in every mouse and in all four signals.",
        4,
        "Expected; mainly a check that the recordings behave as they should.",
    ),
    Score(
        "Cells are more active with the lights on",
        "neural",
        7,
        "In every mouse and signal, at rest and while moving; the first minute of every recording is dark and differs in behaviour.",
        6,
        "Light acts on these neurons beyond its effect on movement.",
    ),
    Score(
        "Light and movement change how often calcium events occur, not their shape",
        "both",
        7,
        "Frequency is clear in nearly every mouse; in cell bodies the peak does rise a little.",
        4,
        "Tells how the two effects come about, and that they are not optical.",
    ),
    Score(
        "Some cells are tuned to head direction and to place, weakly",
        "both",
        6,
        "More cells than chance, but the two kinds of tuning are not separated in this maze.",
        6,
        "The signal this area is expected to carry, and the basis of every question about it.",
    ),
    Score(
        "Tuning to head direction and place is well above what the test gives with the behaviour of another mouse",
        "both",
        8,
        "All four signals, all kinds of ROI, and also with image movement regressed out.",
        5,
        "Supports the finding above it more than it adds to it.",
    ),
    Score(
        "Tuning remains in complete darkness",
        "both",
        6,
        "Shown for the cells as a group at equal numbers of events; not for single cells in head direction.",
        9,
        "The central question: whether these neurons need vision to keep their heading.",
    ),
    Score(
        "Fewer ROIs are tuned to head direction in the dark",
        "both",
        5,
        "Agrees over the four signals, but is not shown with equal numbers of events, nor by the decoder.",
        6,
        "Could mean that visual cues sharpen the heading signal, or only that there are fewer events in the dark.",
    ),
    Score(
        "Wall tuning is not specific to cells",
        "both",
        3,
        "Rests on rejected ROIs as a control, which is no longer done; the model of each cell points the other way.",
        4,
        "If right, walls could not be counted among the things these cells follow.",
    ),
    Score(
        "Behaviour predicts most cells, but only a few per cent of their activity",
        "both",
        8,
        "Tested on held-out time in every mouse, with the activity of another mouse as the control.",
        5,
        "Shows how much of the activity the measured behaviour leaves open.",
    ),
    Score(
        "In that model movement and the walls around the head count most, in the dark as in the light",
        "both",
        6,
        "Tested on held-out time, but the variables go together in corridors and the model was fitted once.",
        7,
        "Would mean a code relative to the head that does not need vision.",
    ),
    Score(
        "Head direction can be decoded from the population only weakly, and what is decoded is tied to place",
        "both",
        7,
        "Better than chance in every recording, and it fails from one part of the maze to another.",
        7,
        "Would speak against a heading signal that is the same all over the maze in these populations.",
    ),
    Score(
        "Activity does not give away the next turn",
        "both",
        7,
        "Found twice, in cell bodies and in all ROIs; single cells only, not the population.",
        5,
        "A signal of the coming turn would point to a part in choosing the route.",
    ),
    Score(
        "Activity during a peek resembles that of an entry into the same arm",
        "both",
        5,
        "Every mouse in dF/F0, little in calcium events and dendrites; heading at one place is not excluded.",
        8,
        "Activity would follow where the head is, without the body going there.",
    ),
    Score(
        "Activity does not show which way the mouse had come",
        "both",
        5,
        "No more than chance in single ROIs, with few passes to compare; the population was not tested.",
        5,
        "The mice do remember it, so the memory would lie elsewhere or in the population.",
    ),
    Score(
        "The activity of cell bodies stays autocorrelated over about 2 to 3 s",
        "neural",
        7,
        "Narrow interval over many cells; the lower end is near the smoothing of the spike inference.",
        3,
        "A basic property of the cells that does not change with light, movement or cell type.",
    ),
    Score(
        "Cell bodies imaged together share little activity, no more than control ROIs at the same distance",
        "neural",
        5,
        "That it is little is clear; the second half rests on rejected ROIs as a control.",
        4,
        "Bears on whether there is an ensemble to decode from.",
    ),
    Score(
        "Once the model of each cell is taken out, cell bodies are less correlated with the lights on than off",
        "neural",
        5,
        "In most mice, but very small and dependent on what the model leaves.",
        5,
        "Could be vision separating the neurons, or a state that differs in the dark.",
    ),
    Score(
        "Dendrites that fire with a cell body share most of their transients with it",
        "neural",
        6,
        "Clear in timing against shuffled onsets; no pair was confirmed anatomically.",
        6,
        "Shows how far dendrite and cell body go together in a freely moving mouse.",
    ),
    Score(
        "Penk+ and Penk⁻CamKII+ cells look alike in the maze",
        "both",
        4,
        "No difference over many measures, but with 4 Penk⁻CamKII+ mice only a large one would be seen.",
        9,
        "The question the recordings were made for.",
    ),
    Score(
        "The rise in activity with light does not differ between the cell types over cells; per mouse it tends to be larger in Penk⁻CamKII+ mice, in the cells and around them",
        "neural",
        5,
        "Two tests over cells agree; the tendency between mice cannot be settled with 4 in one group.",
        6,
        "Dependence on visual cues is one of the comparisons the recordings were made for.",
    ),
)

HEADS = (  # key, heading, direction of the first click, width
    ("order", "Order", 1, "64px"),
    ("category", "Category", 1, "92px"),
    ("finding", "Finding", 1, "19%"),
    ("", "Result", 0, ""),
    ("confidence", "Confidence", -1, "96px"),
    ("interest", "Interest", -1, "78px"),
    ("firm", "How firm", 1, "118px"),
)


def join(rows: list[tuple]) -> list[tuple]:
    """The findings ``(title, result, label, section)`` in their order, each with its score.

    Returns ``(order, score, result, label, section)``. Stops the build when findings and
    scores do not belong together one to one.
    """
    by_title = {r[0]: r for r in rows}
    known = {s.title for s in SCORES}
    missing = [t for t in by_title if t not in known]
    gone = [s.title for s in SCORES if s.title not in by_title]
    if missing or gone or len(by_title) != len(rows):
        raise SystemExit(
            f"Key findings and finding_scores.py disagree. Without a score: {missing}; "
            f"scored but not on the page: {gone}; on the page twice: {len(rows) - len(by_title)}."
        )
    return [(i, s, *by_title[s.title][1:]) for i, s in enumerate(SCORES, 1)]


def score_cell(name: str, value: int, why: str) -> str:
    """A score as a table cell: the number, a bar of its size, and the reason for the pointer."""
    text = escape(f"{name} {value} of 10\n{why}", quote=True)
    return (
        f'<td class="sc" data-l="{name}"><span tabindex="0" role="img" aria-label="{text}" '
        f'style="--v:{value}">{value}</span></td>'
    )


def table(rows: list[tuple], tag, labels: list[str]) -> str:
    """The key findings as a table whose columns the page script sorts.

    ``tag`` turns a label into HTML; ``labels`` gives the labels in the order in which the
    column "How firm" is sorted.
    """
    head = "".join(
        f"<th{f' style=width:{w}' if w else ''}"
        + (
            f' data-k="{k}" data-first="{d}"><button type="button">{h}</button></th>'
            if k
            else f">{h}</th>"
        )
        for k, h, d, w in HEADS
    )
    body = "".join(
        f'<tr data-order="{i}" data-category="{CATEGORIES.index(s.category)}" '
        f'data-confidence="{s.confidence}" data-interest="{s.interest}" '
        f'data-firm="{labels.index(label)}"><td class="n" data-l="Order">{i}</td>'
        f'<td data-l="Category">{s.category}</td>'
        f'<td><a href="#{section}"><b>{s.title}</b></a></td><td>{result}</td>'
        + score_cell("Confidence", s.confidence, s.confidence_why)
        + score_cell("Interest", s.interest, s.interest_why)
        + f"<td>{tag(label)}</td></tr>"
        for i, s, result, label, section in join(rows)
    )
    return f'<table id="findings"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'
