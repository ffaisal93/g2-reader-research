# Method diagrams

The paper uses `draft_refine_overview.pdf` and `adaptive_refine_overview.pdf`.
The corresponding SVG files retain editable text; PNG files are 300-dpi previews.
The complete original drawing source is `scripts/draw_method_diagrams.py`.

Rebuild both diagrams from the paper directory with `make schematics`.
`make figures` also rebuilds them. Existing PDFs compile directly on Overleaf;
Python is needed only to change the drawings.

## Design reference

[Chen Liu, Figures for Papers](https://github.com/ChenLiu-1996/figures4papers),
commit `0ddfbd3fc9892e804a3fa01ae46bd0d32617f2aa`.
The repository was cloned to `../figures4papers` at the user's request.
The relevant instructions are `scientific-figure-making/SKILL.md` and
`references/design-theory.md`, `references/common-patterns.md`, and `references/api.md`.
Its minimalist hierarchy, muted blue/green palette, consistent typography,
explicit flow arrows, and vector export conventions informed these figures.
The user-selected palette assigns dark blue (#19323C) to answer flow, bright red (#F2545B) to refinement, and indigo (#3D348B) to trained verification/policy components. Pale fills are derived tints; neutral text preserves contrast. Shape,
labels, and dashed lines supplement color, so meaning is not color-only.
No external artwork, figure panels, or plotting code were copied.

## Shared visual language

Both diagrams use a framed online-generation panel, consistent stage boxes,
font hierarchy and arrowheads, and a legend below the panel. Dark blue
(#19323C) denotes draft/answer flow and coral (#F2545B) evidence collection
and refinement. Indigo (#3D348B) is reserved for trained verification and
policy modules, which occur only in Adaptive-Refine. Draft-Refine marks its
fixed DR-VT-only text branch with dashed outlines and arrows. Its Search and
Edit stages use the same refinement color as in Adaptive-Refine.

## Adaptive-Refine scope

The current paper figure shows **online generation only**. It expands conditional
refinement into Search, Locate, Ground, Edit, and checking of the refined answer.
The refined answer R loops back to the same source checker, and its score goes directly to candidate reranking without repeating the initial-draft refinement gate. The original drafts remain available for final candidate ranking. The frozen
action tree and its final answering routes are also online components.
Offline checker training and offline action-policy training are deferred to a
future separate figure. The previous three-panel drawing and code are preserved
in the `backups/adaptive_online_only_*` snapshot.

Only the three routes selected by the deployed policies are displayed online:
keep the selected answer, structured visual answering, and modality fusion.
DR-V and DR-VT remain offline candidate actions in the training record but are
not drawn in the deployment figure. The input box refers to retrieved text
sharing source documents with the images and scores from the source checker.

The adaptive figure includes a legend: dark blue (#19323C) = drafting/data/answer flow,
bright red (#F2545B) = conditional refinement, indigo (#3D348B) = trained source
checker/model-specific action-policy.

## Method checks

- Draft-Refine keeps its draft path separate from evidence collection.
- The question-only Search stage receives no page images.
- Locate receives the original retrieved pages; Ground reads selected whole pages.
- The DR-VT text branch is a fixed configuration, not an online policy choice.
- Edit receives the draft and evidence notes, rather than original images.
- Adaptive-Refine uses ranking to select a draft, then quality estimates to
  trigger refinement, then ranks every available candidate again.
- Both initial drafts remain available after refinement.
- The model-specific action-policy uses its frozen selected routes online.
  A document-source rule can avoid draft checking; a source-checker rule must
  obtain its required scores first. The five-action training record is unchanged.
- Offline teacher labels, action outcomes, and GPU generation timings are
  separated from inference. They are not inference inputs.
- The label "Reuse cached evidence state for each answer check" refers to verification, not a claim that verification
  is free or requires no extra resident model.

## Validation

The drawing script checks that text inside rectangular nodes fits their bounds and that every corner of the decision label lies inside its diamond.
The rendered previews and the figures placed in the paper are also inspected
visually. The diagrams are conceptual method descriptions, not quantitative
result plots; no synthetic performance values are introduced.

## New single-column companions

`draft_refine_column.pdf` and `adaptive_refine_column.pdf` are separate redraws
at a common width of 3.25 inches. Draft-Refine is 3.70 inches tall; Adaptive-Refine
is 4.24 inches tall to separate the refinement loop from the input box and
lengthen the arrow into Drafts. The panels align at the top and fit
side by side across two ACL columns, occupying approximately half a page including
a concise shared caption. PDF/SVG/300-dpi PNG versions are exported.

`methods_side_by_side.pdf` is the paired visual preview.
`methods_side_by_side.tex` is the active LaTeX figure wrapper using two
minipages, so no subcaption package is required. Use it with
`\input{figures/methods_side_by_side}` when replacing the existing full-width
figures. It is now inserted in the manuscript in place of the two full-width method figures.

Rebuild the new versions with `make compact-schematics`; `make schematics`
rebuilds both the original full-width diagrams and the compact companions.
The drawing source is `scripts/draw_compact_method_diagrams.py`.
The full-width original files are preserved; the manuscript now uses the compact pair.

The compact panels share matching boxed input bands and a consistent input-to-draft arrow. The Adaptive-Refine input arrow crosses the refinement loop with a white separation, not a junction.

Draft-Refine text retrieval shows two inputs explicitly: the query from Search
and the text index of the same question-specific document pool. The chunks
are retrieved from that index, not extracted from the selected page images.

## Active E2, E3 and E4 experiment figures

The manuscript now uses three separate figures:

- `e2_draft_refine.pdf`: fixed DR-V with an optional DR-VT text branch.
- `e3_check_refine.pdf`: standalone Check-and-Refine, one source checker reused for J/Td/R.
- `e4_answer_route.pdf`: offline tree fitting and online dependency-aware route execution.

Run `make experiment-schematics` to regenerate their PDF, editable SVG and
300-dpi PNG versions. Source: `scripts/draw_experiment_diagrams.py`, importing
shared drawing helpers from `draw_compact_method_diagrams.py` and palette from
`draw_method_diagrams.py`. Keep these three scripts together in `scripts/`.
The LaTeX wrappers share each figure's basename. E2 and E3 use one column; E4
uses two columns with separate offline/online panels. Earlier paired and
full-width assets are archived and no longer included by `main.tex`.

E3's Edit revises J even when Td initially ranks higher. R reuses the source
checker and its ranking score bypasses the initial quality gate. E4 can select
visual answering before E3; rules requiring E3 features invoke it once and then
resume. Its online panel shows generic traversal: compare the required feature with its
learned cutoff, follow the corresponding branch and repeat until a leaf selects
one of all five available routes. The question itself is not thresholded.
