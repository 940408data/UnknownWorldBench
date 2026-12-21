# Development contract v1

Candidate IDs are row indices of a shuffled public matrix X. Labels, generator, optimum,
holdout and pair identity stay in the trusted process. The policy receives a fresh JSON
message for each ask with X, its own allowed observations, remaining turns, strategy seed,
group, role and visible cards. tell appends one accepted observation. submit freezes a
recommendation before scoring. The G5 broker resolves conflicts from ranked reserves.
No mutable policy state is shared between runs.

The host Oracle implements describe, initialize, query, status and submit. Initialization
is atomic and counts once. Each unique accepted ID consumes one unit. Rejected events
are logged and consume zero. The example in tests/fixture.json must score 0.75.

Only the API broker holds credentials. It accepts bounded prompts for synthetic tasks.
Public outputs exclude raw PV data, private labels, full trajectories and credentials.
