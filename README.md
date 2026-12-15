# thumbwalk

A [Gymnasium](https://gymnasium.farama.org/) environment where the learnable agent is the
**viewer**, not the recommender.

## The inversion

[RecSim](https://github.com/google-research/recsim) (Google, 2019) and
[SARDINE](https://github.com/naver/sardine) (Naver, 2024) simulate a *user*, and the learnable
agent is the *recommender*: it proposes a slate of items to that simulated user and learns to
maximize engagement.

`thumbwalk` flips this. The recommender is a **fixed, non-learnable two-stage funnel** — part
of the environment's dynamics, like physics in a robotics sim. The learnable agent is the
**viewer**: on every step it sees one "playing" thumbnail (the current video) plus a slate of
related thumbnails, and takes exactly one of **5 x slate_size** actions (see "Action space"
below). You train agents that model *how people watch*, not how to recommend to them.

The recommender ([`thumbwalk/recommender.py`](thumbwalk/recommender.py)) is modeled on
Covington, Adams & Sargin, *"Deep Neural Networks for YouTube Recommendations"* (2016):

1. **candidate generation** — with watch history, retrieve the nearest neighbors of a
   *viewing profile* (a watch-fraction-weighted average of up to the last 50 watched items,
   Covington et al.'s history window) in embedding space (optimizes recall). With no history
   yet (cold start, e.g. the very first slate of an episode), falls back to
   popularity-weighted sampling, the demographic-prior stand-in Covington et al. use for new
   users; this is also what anchors the episode's initial slate.
2. **ranking** — scores candidates by profile affinity and popularity, demotes items that have
   been shown repeatedly without being watched (sec. 4.1 of Covington et al.), applies the two
   negative-feedback suppressions below (which also filter stage 1), and injects 1-2 exploration items sampled from
   farther away (optimizes precision, adds serendipity/freshness), each at a random slate position: where a real
   platform puts them is not public, and a fixed slot would let a viewer find them by position alone.

Two explicit negative-feedback actions follow Ricks & McCrosky, *"Does This Button Work?"*
(2022), the only published measurement found of YouTube's own controls' effect:

- **"No me interesa"** soft-suppresses the marked item's k-NN neighborhood (~11% drop in
  similar recommendations, `not_interested_factor` default `0.89`).
- **"No recomendar canal"** soft-suppresses every item sharing the marked item's *channel*
  (~43% drop, the more effective control, `channel_suppression_factor` default `0.57`).

Both are multiplicative and floor-clamped (never reach exact zero), matching the report:
neither control ever achieves full suppression. They act on **candidate generation** too,
not only on ranking: the `k` candidates are the best of a `k * pool_multiplier` nearest
neighbor pool by affinity times feedback weight, so a suppressed channel or neighborhood can
drop out of the candidates and let farther items in (applied only at ranking, a mark could
just reorder the same `k` nearest items). Impression demotion stays ranking-only.

Marks are cleared on `reset()`, except with `options={"keep_suppression": True}`: on
YouTube they belong to the account, so a caller that restarts at the same video after the
suggestions run out (a continuation, see `start_history`) should keep them.

## Package layout

```
thumbwalk/
  corpus.py        # loads a preprocessed corpus (embeddings, clusters, channels, popularity)
  recommender.py   # the fixed two-stage funnel: candidate_generation() + rank()
  click_model.py   # configurable "simulated viewer" click models for baselines
  env.py            # the Gymnasium environment: ThumbwalkEnv
scripts/
  preprocess.py     # folder of images -> corpus + variety/noise analysis
examples/
  random_agent.py   # random-acting agent, prints a trajectory
tests/
```

## Quickstart

```bash
pip install -r requirements.txt
pip install -e .
```

### 1. Preprocess a folder of images into a corpus

```bash
python scripts/preprocess.py --input path/to/thumbnails --output corpus/ --embedder clip --k 15
```

This embeds every image, clusters the embeddings (KMeans with an auto-chosen k, plus HDBSCAN
for outlier detection), builds a k-NN index, infers a **channel** id per image from its
top-level subfolder (one folder per YouTube channel, e.g. `thumbnails/MrBeast/...`; images with
no subfolder each get their own singleton channel), and writes everything
`thumbwalk.corpus.Corpus` needs to `corpus/`. It also writes `corpus/analysis/`: a 2D
projection colored by cluster, an entropy histogram, an entropy-vs-isolation scatter with
outliers flagged, per-cluster contact sheets, a "noisiest images" montage, and a
`summary.json` — enough to visually confirm the corpus has genuine variety (distinct clusters)
*and* some noisy/outlier images.

Popularity defaults to uniform (no view-count metadata is read from a folder of images alone);
pass a real popularity signal into `Corpus(..., popularity=...)` directly if your dataset
carries one, to get a non-trivial cold-start / demographic-prior effect.

### Raw pixels for pixel-based agents (optional)

A corpus directory may also carry a `pixels.npy` (float32 in `[0, 1]`, shape `(n, H, W)` or
`(n, H, W, C)`, index-aligned). `Corpus.load` memory-maps it automatically and exposes
`corpus.has_pixels`, `corpus.pixel_shape` and `corpus.pixels_by_row(row)`.

Nothing in the environment or the recommender reads it: both stay on `embeddings`. It is
there for agents whose encoder learns from the image itself, which matters when
`embeddings` come from a pretrained model and the experiment also uses that same
representation to evaluate diversity — reward and evaluation sharing a representation makes
the comparison circular. An agent reads pixels only for the items it actually looks at.

`--embedder` accepts `clip` (default, needs `open_clip_torch` or `transformers`+`torch`),
`resnet` (needs `torchvision`), or `autoencoder` (a zero-extra-dependency PCA embedder that
always works, useful without a deep-learning stack installed). If the requested embedder's
optional dependencies aren't installed, preprocessing automatically falls back down that list
with a warning, so the script always runs.

### 2. Run an agent against it

```bash
python examples/random_agent.py --corpus-dir corpus/
```

Or skip preprocessing entirely and try the environment with a small in-memory synthetic corpus:

```bash
python examples/random_agent.py
```

This runs a uniform-random VIEWER policy for one episode and prints each step: the action
taken (watch with a time fraction, "No me interesa", or "No recomendar canal", and which slate
position), the resulting current video, the running count of suppressed items, and the reward.

### 3. Use it in your own training loop

```python
from thumbwalk.corpus import Corpus
from thumbwalk.env import ThumbwalkEnv, ThumbwalkEnvConfig

corpus = Corpus.load("corpus/")

def my_reward_fn(context: dict) -> float:
    # context: video_id_before, action, action_type, position, clicked_id,
    #          watch_fraction, is_watch, is_not_interested, is_no_channel,
    #          invalid_action, masked_count
    return 1.0 if context["is_watch"] else 0.0

env = ThumbwalkEnv(corpus, ThumbwalkEnvConfig(
    slate_size=10,
    k=15,
    exploration_slots=1,
    history_window=50,              # Covington et al.'s last-50-watches window
    not_interested_factor=0.89,     # ~11% drop (Ricks & McCrosky 2022)
    channel_suppression_factor=0.57,  # ~43% drop, the more effective control
    horizon=50,
    reward_fn=my_reward_fn,
))

obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

`thumbwalk` ships a thin, generic placeholder reward (`0.0` on watch, `-1.0`
otherwise) — not tied to any research metric — so the environment is
minimally sane to run out of the box; `reward_fn` lets you override it with
whatever your research actually needs to measure (entropy/diversity,
engagement, regret, fairness...).

## Action space

On every step the viewer takes exactly **one** decision among `Discrete(4 * slate_size)`
actions, encoding a slate position `k` and an action type `j` as `a = j * slate_size + k`:

| `j` | Action | Changes current video? | Effect |
|---|---|---|---|
| 0 | watch, half | yes -> `slate[k]` | implicit signal, watch_fraction=0.5 |
| 1 | watch, full | yes -> `slate[k]` | implicit signal, watch_fraction=1.0 |
| 2 | "No me interesa" on `slate[k]` | no | suppresses `slate[k]`'s k-NN neighborhood |
| 3 | "No recomendar canal" on `slate[k]` | no | suppresses `slate[k]`'s whole channel |

There is no "abandon" (0%) watch time: a 0% view would still become the current video and
count as a watch while carrying no relevance signal, so it is not offered as an action.

Watching and picking a watch-time fraction are a single step on purpose: between clicking a
thumbnail and starting to watch, the agent gains no new observation (it already saw the
thumbnail in the slate), so splitting it into two steps would just lengthen episodes for free.
Negative-feedback actions are, for the same reason, an *alternative* to watching rather than a
separate pre-step: marking consumes one of the episode's fixed number of decisions exactly like
watching does, so it has a real opportunity cost instead of being free to spam.

## Observation space

- **Observation** (`gymnasium.spaces.Dict`): `video_embedding`, `video_id`, `slate_embeddings`
  (shape `(N, D)`), `slate_ids`, `slate_mask` (1.0 = real item, 0.0 = padding if the
  recommender's reachable pool has shrunk below the slate size), and `slates_used_frac`
  (`[0, 1]`, how much of the current scroll session's `max_suggestions` lazy-load budget has
  been spent since the last watch — the only way a policy can perceive it's about to be
  truncated for not picking anything, since `info`'s raw count isn't fed to a policy network).
  Only embeddings and integer ids are in the observation, so the env is fully usable headless;
  image paths and string ids are available in `info` for a renderer.
- **Action** (`Discrete(4 * N)`): see table above.

### Scrolling without acting

`env.request_continuation()` serves the next lazy-loaded continuation slate for the *same*
current video without taking a step: no action, no reward, no step count, no funnel
suppression, but the abandoned page is recorded as impressions and the new items count
against `max_suggestions`. It returns `(obs, exhausted)`, where `exhausted=True` means that
budget is spent and the caller should end the episode as `truncated`.

This exists for interfaces that reveal the slate **one suggestion at a time** (a cascade
browsing model, where "not stopping on this thumbnail" just shows the next one and is not
one of the viewer's decisions). Going through a negative-feedback action to get fresh
suggestions instead would conflate "I don't want this" with "keep scrolling". Agents that
work on the whole slate at once never need this method.

### Marking several items, then watching one

`env.apply_feedback(item_row, action_type)` records "Not interested" / "Don't recommend
channel" on one item and changes nothing else: same slate on screen, no reward, no step
count. Interfaces where the viewer decides on the **whole slate at once** call it once per
marked item and then `env.step(...)` with the watch action, which builds the next slate with
every mark already in effect.

## Running the tests

```bash
pip install pytest
pytest tests/ -v
```

Tests run against a small synthetic corpus (planted Gaussian clusters + outlier points, grouped
into multi-item channels) and require only `numpy`/`scikit-learn`/`gymnasium` — none of the
optional embedder/clustering/projection dependencies.

## License

MIT — see [LICENSE](LICENSE).
