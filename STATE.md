# Research state

Written only by the main agent. The rules are in `CLAUDE.md`.

## First round: in progress
- Linear and polynomial regression: not yet
- Logistic regression: not yet (the first model had no model selection, so it is not a fair try)
- Naive Bayes: not yet
- Kernel methods: not yet
- Clustering: not yet
- Dimensionality reduction: not yet
- Neural networks: not yet

## Directions
- **First model.** BROAD. From: the project rules. **Closed:** its question was answered; it is the reference for later results.
- **Logistic regression and the final class choice:** how much of the failure on `<30` can be repaired by how costs, class sizes and penalties are handled, and what remains? BROAD. From: the first model. **Active**
- **Linear and polynomial regression:** what does fitting 0/1 targets with squared error lose or gain, and do products of columns hold information that a linear model misses? BROAD. From: the first round. **Active**
- **Naive Bayes:** how much does the independence assumption cost on these columns, and which columns break it? BROAD. From: the first round. **Active**
- **Kernel methods:** does similarity between patients hold information that a linear model on the same rows misses? BROAD. From: the first round. **Active**
- **Neural networks:** can learned features separate the classes better than logistic regression, above all `<30` from `>30`? BROAD. From: the first round. **Active**
- **Clustering and dimensionality reduction:** does structure found without labels line up with readmission, and what is lost when columns are compressed? BROAD. From: the first round. **Waiting** for a free place (at most 5 subagents); two method families depend on it.
- **Diagnoses:** do they hold information about `<30` that separate codes hide? FOCUS, following the first model, where removing them changed nothing. **Waiting** for a free place; it decides whether better input could help every method.
