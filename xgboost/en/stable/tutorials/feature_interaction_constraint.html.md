# Feature Interaction Constraints

The decision tree is a powerful tool to discover interaction among independent
variables (features). Variables that appear together in a traversal path
are interacting with one another, since the condition of a child node is
predicated on the condition of the parent node. For example, the highlighted
red path in the diagram below contains three variables: $x_1$, $x_7$,
and $x_{10}$, so the highlighted prediction (at the highlighted leaf node)
is the product of interaction between $x_1$, $x_7$, and
$x_{10}$.

![image](_static/feature_interaction_illustration1.svg)

When the tree depth is larger than one, many variables interact on
the sole basis of minimizing training loss, and the resulting decision tree may
capture a spurious relationship (noise) rather than a legitimate relationship
that generalizes across different datasets. **Feature interaction constraints**
allow users to decide which variables are allowed to interact and which are not.

Potential benefits include:

* Better predictive performance from focusing on interactions that work –
  whether through domain specific knowledge or algorithms that rank interactions
* Less noise in predictions; better generalization
* More control to the user on what the model can fit. For example, the user may
  want to exclude some interactions even if they perform well due to regulatory
  constraints.

## A Simple Example

Feature interaction constraints are expressed in terms of groups of variables
that are allowed to interact. For example, the constraint
`[0, 1]` indicates that variables $x_0$ and $x_1$ are allowed to
interact with each other but with no other variable. Similarly, `[2, 3, 4]`
indicates that $x_2$, $x_3$, and $x_4$ are allowed to
interact with one another but with no other variable. A set of feature
interaction constraints is expressed as a nested list, e.g.
`[[0, 1], [2, 3, 4]]`, where each inner list is a group of indices of features
that are allowed to interact with each other.

In the following diagram, the left decision tree is in violation of the first
constraint (`[0, 1]`), whereas the right decision tree complies with both the
first and second constraints (`[0, 1]`, `[2, 3, 4]`).

| ![fig1](_static/feature_interaction_illustration2.svg)   | ![fig2](_static/feature_interaction_illustration3.svg)   |
|----------------------------------------------------------|----------------------------------------------------------|
| forbidden                                                | allowed                                                  |

## Enforcing Feature Interaction Constraints in XGBoost

It is very simple to enforce feature interaction constraints in XGBoost.  Here we will
give an example using Python, but the same general idea generalizes to other
platforms.

Suppose the following code fits your model without feature interaction constraints:

```python
model_no_constraints = xgb.train(params, dtrain,
                                 num_boost_round = 1000, evals = evallist,
                                 early_stopping_rounds = 10)
```

Then fitting with feature interaction constraints only requires adding a single
parameter:

```python
params_constrained = params.copy()
# Use nested list to define feature interaction constraints
params_constrained['interaction_constraints'] = '[[0, 2], [1, 3, 4], [5, 6]]'
# Features 0 and 2 are allowed to interact with each other but with no other feature
# Features 1, 3, 4 are allowed to interact with one another but with no other feature
# Features 5 and 6 are allowed to interact with each other but with no other feature

model_with_constraints = xgb.train(params_constrained, dtrain,
                                   num_boost_round = 1000, evals = evallist,
                                   early_stopping_rounds = 10)
```

## Using feature name instead

XGBoost’s Python and R packages support using feature names instead of feature index for
specifying the constraints. Given a data frame with columns `["f0", "f1", "f2"]`, the
feature interaction constraint can be specified as `[["f0", "f2"]]` (Python) or
`list(c("f0", "f2"))` (R, when passing them to function `xgboost()`).

## Advanced topic

A feature can split at the root regardless of its group membership. For a branch to use
multiple distinct features, at least one interaction group must contain all of them.
A feature omitted from every group can therefore split repeatedly on the same branch.

With `[[1, 2], [2, 3, 4]]`, a root split on feature `2` leaves both groups available.
Either child can split on any feature in their union, `{1, 2, 3, 4}`. If one child then
splits on feature `1`, only `[1, 2]` contains both features used on that path.

![image](_static/feature_interaction_illustration4.png)
```rst
``{1, 2, 3, 4}`` represents the sets of legitimate split features.
```

This has lead to some interesting implications of feature interaction constraints.  Take
`[[0, 1], [0, 1, 2], [1, 2]]` as another example.  Assuming we have only 3 available
features in our training datasets for presentation purpose, careful readers might have
found out that the above constraint is the same as simply `[[0, 1, 2]]`.  Since no matter which
feature is chosen for split in the root node, all its descendants are allowed to include every
feature as legitimate split candidates without violating interaction constraints.

With `[[0, 1], [1, 3, 4]]`, a root split on feature `0` leaves only group
`[0, 1]` available. After a split on feature `1`, that same group is the only
one containing the full path. The candidates for the next split are still `{0, 1}`.

![image](_static/feature_interaction_illustration6.png)
```rst
Either child can split on feature ``0`` or feature ``1``.
```
