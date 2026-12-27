For every pair/group return channel_assessment with relationship, explanation,
and evidence_quote. Relationships are same_field_merge, distinct_claims,
not_applicable, or unresolved. This is an explicit check before your decision,
and it answers ONE question: is a pseudocolour merge or channel representation
the explanation for this match? Use not_applicable when that question does not
arise -- no merge is in play, or the candidates are not the same field at all.
This vocabulary is not the relationship_assessment vocabulary and the two
fields are not required to agree token-for-token; they may not contradict each
other, and a disclosed same_field_merge beside a relationship of
distinct_claims (in either field) is a contradiction.

A grayscale fluorescence panel can be one component of a pseudocolor merge.
The merge inherits that component's structures AND pixel-scale grain. Neither
high correlation nor identical grain makes this an independent exposure claim.
Inspect candidate labels (including primes), the full figure, and the caption;
map each candidate to its channel, specimen and experimental condition.
Derived red/green/blue component attachments are representations of candidate
A or B, never additional specimens. Component correlations flag a possible
relationship only; a negative or unavailable measurement cannot exclude it.

Use same_field_merge only when the actual A/B labels and a contiguous caption
quotation establish that these candidates depict the same field and its merge
or alternative channel representation. Return innocuous/caption_explained and
copy that quotation into both evidence_quote fields. A caption discussing an
overlay elsewhere in the figure does not clear unrelated panels or a whole
group. Missing labels/context require unresolved, not an assumed clearance.

For issue, channel_assessment must be distinct_claims or not_applicable. When
grayscale/color component agreement is present, distinct_claims is required:
quote the actual caption claim and explain which candidate labels assert
different specimens, treatments or observations and why a disclosed merge
cannot explain this particular pair. Recoloring is not proof of innocence.
Do not infer distinct claims merely from different stains/channel names,
grayscale versus color, or a high grain correlation. If undecidable, unresolved.
