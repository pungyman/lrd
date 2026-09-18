# Editorial map

Internal guide for keeping the paper's argument cumulative rather than repetitive. Each major idea
has one primary home. Other sections may signpost it, but should not restate the full argument.

## Argument by section

| Section | Primary job | Distinctive idea or insight | Avoid |
|---|---|---|---|
| Abstract | State the question, tests, and headline findings | Accuracy alone can hide failure of the full task | Interpretation beyond what the paper demonstrates |
| Introduction | Motivate the causal-identification problem and separate the three claims | Geometry, containment, and causal effect require different evidence | Repeating the full prompt-control interpretation before the evidence |
| Related work | Locate the paper among representation geometry, erasure, steering, and multilingual prompting | Prior results motivate the questions but do not settle them | Re-summarizing our findings |
| Setup | Define models, datasets, subspaces, probes, interventions, and metrics | Joint accuracy operationalizes the complete task contract | Interpretive claims or result previews |
| Geometry | Establish what the estimated spans align with | Similar capture profiles need not imply identical directions or containment | Claims that captured variance is stored exclusively in the span |
| Probes | Test what projection disrupts and what survives | Readout failure is not erasure; retraining reveals surviving information | Behavioral claims about generation |
| Intervention results | Evaluate the design grid under accuracy, fidelity, and their joint criterion | Selectivity may matter more than intervention strength | Re-explaining prompt controls |
| Prompt controls | Test whether contextual language routing reproduces the behavioral pattern | Computation elicitation and output-language realization can be partly decoupled | Treating prompt effects as proof of internal reasoning language |
| Conclusion | Synthesize the three evidence streams into one methodological lesson | A causal story is credible only when edited geometry, removed information, and changed behavior agree | New experiments, numbers, or duplicated exposition |

## Theme ownership

### Accuracy can mask language substitution

- Introduction: motivate the failure mode once.
- Intervention results: provide the direct evidence and practical consequence.
- Prompt controls: diagnose an alternative route to the same behavioral pattern.
- Conclusion: state the broader implication once, without replaying the evidence.
- Preferred phrase `linguistic regime`: reserve for the introduction's final synthesis or use only
  once elsewhere, not as a recurring explanation.

### Geometry is not containment

- Introduction: pose the distinction.
- Geometry: measure alignment with translation-associated variation.
- Probes: establish that language remains decodable after projection.
- Conclusion: compress to one methodological sentence.

### Intervention strength is not causal cleanliness

- Intervention results: primary home. Use the rank-one result to motivate selectivity.
- Limitations: discuss held-out confirmation, not the interpretation again.

## Placement for future insights

- A new observation about subspace shape, depth, or estimator agreement belongs in Geometry.
- A new claim about what information survives an edit belongs in Probes.
- A new interpretation of rank, dose, or operator behavior belongs in Intervention results.
- A new contrast between activation editing and contextual elicitation belongs in Prompt controls.
- A general lesson belongs in the Conclusion only if it follows from at least two evidence streams.
- If an insight has no unique evidential home, cut it rather than adding another summary paragraph.
