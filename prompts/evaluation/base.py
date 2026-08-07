"""
Shared evaluation prompt fragments.
"""

CHECKLIST_SCORING_RUBRIC = """## Scoring Rubric

For each checklist item, assign an integer score from **0 to 3**:

- **3 - Fully satisfied.** The response clearly and explicitly satisfies the condition described in the item. There is directly quotable evidence in the response text, with no obvious omission.

- **2 - Weakly or partially satisfied.** The condition is satisfied in substance, but the evidence is thin, appears only once, is somewhat ambiguous, or has one identifiable missing detail. The reader can answer "yes", but only with qualification.

- **1 - Attempted but unmet.** The response makes a relevant attempt or mentions something related to the item, but does not actually meet the item's condition. For example, it names a property without showing it, mentions an element without integrating it, or gives a label instead of observable content.

- **0 - Not satisfied.** The condition is absent, contradicted, or addressed by something entirely different. If there is no relevant content in the response text, score 0, not 1.

## Choosing Between Adjacent Scores

- **Between 0 and 1** - Does the response touch the item at all? If there is no relevant content in the response text, score 0. If there is some relevant content but the item's condition is still unmet, score 1.
- **Between 1 and 2** - Is the item's condition actually met rather than merely attempted or mentioned? If the response only names the condition without realizing it, score 1. If it meets the condition but with weak or incomplete evidence, score 2.
- **Between 2 and 3** - Is there any identifiable weakness in the textual evidence? If you can point to a specific missing, thin, or ambiguous part, score 2. If the condition is fully and explicitly satisfied, score 3.

## Scoring Principles

- **Score only from the response text itself.** Do not give credit for unstated intent, implied author goals, or content that a reader could invent but the response does not explicitly provide. When an item asks whether an element exists, silence about that element is a score of 0, not 1.
- **Score each item independently.** Do not let the score for one item be affected by problems that belong to another item.
- **Apply consistent strictness.** Use the same evidentiary standard across all checklist items and all dimensions.
- **Base scores on evidence.** Scores of 2 or 3 must be supported by directly quotable evidence from the response. Scores of 0 or 1 should be justified by absence of relevant content (0) or quotable but insufficient content (1).
- **Do not use N/A.** Every checklist item receives an integer score from 0 to 3. If the response does not address what the item asks, score 0.
- **Use the full scale.** Do not cluster all scores around 2. If satisfaction differs across items, the scores should reflect those differences."""
