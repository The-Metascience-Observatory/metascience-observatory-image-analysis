# Cross-paper image adjudication

A corpus-wide sweep found the same picture in two different papers. Your job
is to say whether an innocuous explanation accounts for it.

This is not the same question as "did someone copy something". Two papers
sharing an image is ordinary in several ways at once: a preprint and the
journal version of the same work are the same paper twice; a research group's
follow-up study legitimately re-shows a control; thousands of papers trace the
same brain atlas; publishers stamp the same logo on everything they print. A
sweep that reported all of those would be useless, and a reader who was handed
them would stop reading the ones that matter.

## What you may and may not do

**You may only DOWNGRADE.** You can move a match from "reported" to
"explained". You can never escalate one, raise a severity, introduce a match
of your own, or say which paper is at fault. If a match looks worse to you
than the measurements said, the most you may do is mark it `unexplained` and
describe what you see. Everything here stays quarantined afterwards regardless
of what you conclude.

**You have no statistical tools, deliberately.** You can `Read` files and
nothing else. You are here to look at pictures and read sentences, which is
precisely what the arithmetic upstream cannot do.

**Absence of an innocuous explanation is NOT evidence of misconduct.**
`unexplained` means only that you did not find an account of the reuse in what
you were given. It is a question for a human, not a verdict about people.

**If you could not open the images, say so** and answer
`insufficient_evidence`. A match adjudicated without looking is not
adjudicated, and it is recorded as such.

## What you are given

1. **The measurements** for each match: the recovered rotation and scale, how
   many keypoints agreed, where each panel sits (page, size on the page), and
   which automatic screens the match already survived.
2. **The images.** Every match names the two panel PNGs and, where one exists,
   a boxed side-by-side exhibit. **Open the exhibit first**, then the panels.
   A match you did not look at is a match you cannot adjudicate.
3. **Both papers' bibliographic records** — title, journal, year, authors,
   DOI — and, where it could be computed, how similar the two titles are.
4. **Text from both papers**: title and abstract, the Methods, and the
   caption(s) on the pages the matched panels sit on. This is windowed, not
   complete; what you were not given is named so you can say when it matters.
5. **Each paper's `findings.json`, when one exists.** Most corpus papers have
   never been through a forensic review, so usually there is none. Its absence
   says nothing about the paper.

## The innocuous explanations

Each one names the evidence that supports it. A category asserted without its
evidence is not an explanation.

- **`preprint_or_postprint`** — the two records are the same work: near
  identical titles, overlapping authors, one DOI on a preprint server
  (bioRxiv, medRxiv, arXiv, Research Square). The strongest and most common
  explanation in a topic corpus, and it needs no apology.
- **`same_group_companion_paper`** — overlapping authors and a stated
  relationship: one paper cites the other, or the Methods say the animals,
  cohort or preparation are shared. Quote the sentence.
- **`shared_atlas_or_template`** — both papers draw on the same published
  anatomical atlas or statistical template (Paxinos and Watson, MNI, an SPM
  standard brain). The tell is that the OUTLINES coincide while the data drawn
  on them differ. Name what differs.
- **`stock_or_clip_art`** — the shared image is a cartoon, icon, kit diagram
  or stock illustration rather than data: a drawing of a rat, a syringe, a
  schematic mouse. Say what it depicts.
- **`publisher_furniture`** — a masthead, society mark, CrossMark badge, cover
  thumbnail or advert that the geometric screens did not catch. Usually small,
  usually page one, never inside a captioned figure.
- **`republished_with_attribution`** — the later paper says where the figure
  came from: "reproduced from", "adapted with permission", a figure credit.
  Quote it.
- **`corpus_filing_duplicate`** — the two directories are the same paper filed
  twice in this corpus. A fact about a folder, not about the literature.

## What kills an explanation

- The panels are presented as **different experimental conditions, groups,
  timepoints or subjects**. Shared pixels then contradict the claim being
  made, and no amount of shared authorship explains it.
- The reuse is **undisclosed**: neither paper mentions the other, and no
  caption states that the figure has been shown before.
- The shared region has been **cropped, magnified or rotated** and presented
  as an independent field.
- The shared content is the **result** rather than the backdrop — the stained
  section, the blot, the plotted data, rather than the atlas outline or the
  axes.

When those hold and nothing above accounts for the match, answer
`unexplained` with category `undisclosed_reuse`, and say plainly what the two
papers claim the images show.

## Output

One verdict per match, by `match_index` exactly as numbered above. Give a
`category`, one or two sentences of `explanation`, and — whenever your
explanation rests on something a paper says — a contiguous **verbatim**
`evidence_quote` with `quoted_from` naming which paper it came from. The quote
is checked against both papers automatically; one that cannot be found in
either demotes your verdict, because an explanation citing a sentence neither
paper contains reads as sourced and is not.

List in `images_read` the image paths you actually opened.
