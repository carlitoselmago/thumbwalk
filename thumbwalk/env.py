"""The Gymnasium environment: a viewer navigating a thumbnail feed.

``ThumbwalkEnv`` is deliberately built around an inversion of the usual
recommender-simulation setup used by RecSim (Google, 2019) and SARDINE
(Naver, 2024). In those environments, the learnable agent IS the
recommender: it proposes a slate to a simulated user model. Here, the
recommender (:class:`thumbwalk.recommender.TwoStageFunnel`) is FIXED and
non-learnable — it is part of the environment's dynamics, not the agent.
The learnable agent is the VIEWER.

Action space (TFM.md, cap. 3, "Entorno de simulación", Figura 3.1): on
every step the viewer takes exactly ONE decision among ``4 * slate_size``
discrete actions, encoding a position ``k`` in the slate and a type ``j``:

  - ``j = 0, 1``: WATCH slate item ``k``, with one of two symbolic watch
    times — half, full. The watched item becomes the new current
    video/profile entry; the recommender uses the watch fraction as an
    implicit relevance signal (Covington et al. 2016). There is no
    "abandon" (0%) watch time: a video watched for 0% would still count as
    the new current video and as a watch while carrying no relevance signal
    at all, so it is not offered as a separate action.
  - ``j = 2``: "Not interested" on slate item ``k`` — explicit negative
    feedback. The current video does NOT change; the recommender
    down-weights items similar to ``k`` (~11% drop, Ricks & McCrosky 2022).
  - ``j = 3``: "Don't recommend channel" on slate item ``k`` — explicit
    negative feedback, channel-scoped. The current video does NOT change;
    the recommender down-weights ``k``'s whole channel (~43% drop).

Both marks act on candidate generation as well as on ranking (see
:mod:`thumbwalk.recommender`), so they change WHICH items are reachable, not
only their order. They persist for the whole episode, and across a reset
called with ``keep_suppression=True``.

The action index is ``a = j * slate_size + k`` (``Discrete(4 * slate_size)``
in Gymnasium): a single flat index covers the "4K acciones" from the TFM
text rather than K clicks + K dislikes. Watching and choosing a watch time
are taken in a single step on purpose (see TFM.md, cap. 3): between
clicking a thumbnail and starting to watch, the agent gains no new
observation, so a second step would be identical to the first and only
lengthen episodes. Negative-feedback actions are, for the same reason, an
*alternative* to watching rather than a separate pre-step: each mark
consumes one of the episode's fixed number of decisions, exactly like a
watch action, so marking has a real opportunity cost.

Lazy-loaded continuation slates (``ThumbwalkEnvConfig.max_suggestions``):
whenever the viewer's action is NOT a watch (i.e. ``j = 2`` or ``j = 3``,
a negative-feedback mark that leaves the current video unchanged), nothing
was selected to play. Rather than reusing the same video/profile to produce
an identical slate forever, the environment mimics YouTube's infinite-scroll
feed: it serves a fresh continuation slate for the *same* video/profile
(same topic, since the video/history did not change) that excludes every
item already shown since the last watch, so scrolling further always
surfaces new suggestions instead of repeats. ``max_suggestions`` caps the
total number of individual items (not slates) shown for one current video
across that whole scroll session, counting the slate already on screen;
left at its default (``None``), it resolves to ``slate_size * 4`` — i.e.
always exactly 4 full slates of lazy-loaded suggestions before giving up,
regardless of ``slate_size``. Once that many items have been shown and
the viewer still hasn't watched anything, the episode ends as
``truncated`` (the simulated viewer gave up scrolling).

The same continuation can also be requested explicitly, without taking a
step, via :meth:`ThumbwalkEnv.request_continuation` -- for interfaces that
reveal the slate one suggestion at a time, where "not stopping on this
thumbnail" means "show me the next one" and is not one of the viewer's
decisions. Scrolling on through that method applies no suppression, so it
does not get confused with negative feedback.

Interfaces where the viewer decides on the whole slate at once (mark several
items, watch one) use :meth:`ThumbwalkEnv.apply_feedback` for each mark --
suppression only, the slate on screen is left untouched -- and then
:meth:`ThumbwalkEnv.step` with the watch action, which builds the next slate
with every mark already in effect.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from thumbwalk.corpus import Corpus
from thumbwalk.recommender import HistoryEntry, Scorer, TwoStageFunnel

#: Symbolic watch fractions for action types j=0,1 (half / full).
WATCH_FRACTIONS: tuple[float, float] = (0.5, 1.0)

#: Action-type indices within one slate position's 4-way block.
ACTION_WATCH_HALF = 0
ACTION_WATCH_FULL = 1
ACTION_NOT_INTERESTED = 2
ACTION_NO_CHANNEL = 3
N_ACTION_TYPES = 4

#: Called once per step with a context dict, must return a scalar reward.
#: Context keys: video_id_before, action, action_type, position, clicked_id,
#: watch_fraction, is_watch, is_not_interested, is_no_channel,
#: invalid_action, masked_count.
RewardFn = Callable[[dict[str, Any]], float]


def _default_reward(context: dict[str, Any]) -> float:
    """Default reward: ``0.0`` when the viewer watches a video, ``-1.0`` otherwise.

    A thin, generic placeholder — not tied to any research metric — so the
    environment is still minimally sane to run out of the box: picking
    nothing to play (a negative-feedback mark, or an invalid click) is
    worse than picking something. Supply your own ``reward_fn`` for real
    research.
    """
    return 0.0 if context["is_watch"] else -1.0


@dataclass
class ThumbwalkEnvConfig:
    """Configuration for :class:`ThumbwalkEnv`.

    Action space is ``Discrete(4 * slate_size)``: ``a = j * slate_size + k``
    with ``k`` the slate position (``0 .. slate_size-1``) and ``j`` the
    action type (see module docstring: 0/1 = watch half/full,
    2 = "Not interested", 3 = "Don't recommend channel").

    ``max_suggestions`` bounds the total number of individual suggested
    items (module docstring), not slates, shown for one current video before
    the viewer watches something. ``None`` (default) resolves, in
    :meth:`ThumbwalkEnv.__init__`, to ``slate_size * 4`` (always 4 full
    slates' worth, whatever ``slate_size`` is); pass an explicit int to
    override. Once the cap is hit without a watch, the episode ends with
    ``truncated=True``.
    """

    slate_size: int = 10
    k: int = 15
    exploration_slots: int = 1
    history_window: int = 50
    not_interested_factor: float = 0.89
    not_interested_floor: float = 0.05
    channel_suppression_factor: float = 0.57
    channel_suppression_floor: float = 0.1
    impression_decay: float = 0.9
    popularity_weight: float = 0.3
    pool_multiplier: int = 3
    far_multiplier: int = 10
    scorer: Optional[Scorer] = None
    horizon: int = 50
    seed: Optional[int] = None
    terminate_on_starvation: bool = False
    max_suggestions: Optional[int] = None
    reward_fn: RewardFn = field(default=_default_reward)


class ThumbwalkEnv(gym.Env):
    """A viewer navigating a feed of thumbnails produced by a fixed recommender.

    Observation (``Dict``):
        - ``video_embedding``: float32 ``(D,)`` — embedding of the current video
          (the most recently watched item; before the first watch, the cold-start
          starting item).
        - ``video_id``: int64 ``(1,)`` — corpus row index of the current video.
        - ``slate_embeddings``: float32 ``(N, D)`` — embeddings of the current slate.
        - ``slate_ids``: int64 ``(N,)`` — corpus row indices of the slate (-1 = padding).
        - ``slate_mask``: float32 ``(N,)`` — 1.0 for real slate items, 0.0 for padding.
        - ``slates_used_frac``: float32 ``(1,)`` in ``[0, 1]`` — how much of the
          current scroll session's lazy-load budget (``max_suggestions``) has been
          spent since the last watch, i.e. ``len(shown so far) / max_suggestions``.
          Without this, a memoryless policy has NO way to perceive "I've scrolled a
          lot without picking anything, I'm about to get cut off" — ``info`` carries
          the raw count (``suggestions_shown_since_watch``) but ``info`` is never fed
          to a policy network, only ``obs`` is. ``1.0`` means the next non-watch
          step truncates the episode.

    Image paths and string ids are NOT part of the observation (so the env
    stays usable headless); they are surfaced in ``info`` for renderers.

    ``reset(options=...)`` accepts:
        - ``start_row`` (int): anchor the episode's current video at this
          corpus row instead of a popularity-weighted cold start. Alone,
          this only changes the exposed *current video*; the slate is
          still built cold (no history yet), i.e. from popularity, same as
          no options at all.
        - ``start_history`` (list of ``(row, watch_fraction)``): makes this
          a CONTINUATION reset instead of a cold start -- the slate is
          built from this history's profile embedding (an actual
          neighborhood), not from popularity. Suppression/impressions
          still reset like any other new episode, unless ``keep_suppression``
          is set. Typical use: resuming at the same video after giving up
          scrolling (``max_suggestions`` exhausted) instead of jumping to an
          unrelated random item.
        - ``keep_suppression`` (bool, default ``False``): keep the
          recommender's memory of the viewer's negative feedback ("Not
          interested" / "Don't recommend channel" weights) and of the
          impressions shown but not watched, instead of clearing them. On
          YouTube these marks belong to the account, not to one scroll
          session: running out of suggestions and coming back to the same
          video does not undo them (Ricks & McCrosky 2022 measure their
          effect over the following weeks). Without it, a mark would only
          last until the current video's suggestions run out.

    Action (``Discrete(4 * N)``): see module docstring.

    :meth:`request_continuation` serves the next continuation slate without
    taking a step, for one-suggestion-at-a-time interfaces.
    """

    metadata = {"render_modes": []}

    def __init__(self, corpus: Corpus, config: Optional[ThumbwalkEnvConfig] = None) -> None:
        super().__init__()
        self.corpus = corpus
        self.config = config if config is not None else ThumbwalkEnvConfig()

        n_items = len(corpus)
        n_slots = self.config.slate_size
        embedding_dim = corpus.embedding_dim

        self.action_space = spaces.Discrete(N_ACTION_TYPES * n_slots)
        self.observation_space = spaces.Dict(
            {
                "video_embedding": spaces.Box(-np.inf, np.inf, shape=(embedding_dim,), dtype=np.float32),
                "video_id": spaces.Box(0, n_items - 1, shape=(1,), dtype=np.int64),
                "slate_embeddings": spaces.Box(
                    -np.inf, np.inf, shape=(n_slots, embedding_dim), dtype=np.float32
                ),
                "slate_ids": spaces.Box(-1, n_items - 1, shape=(n_slots,), dtype=np.int64),
                "slate_mask": spaces.Box(0, 1, shape=(n_slots,), dtype=np.float32),
                "slates_used_frac": spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float32),
            }
        )

        self.funnel = TwoStageFunnel(
            corpus,
            k=self.config.k,
            exploration_slots=self.config.exploration_slots,
            pool_multiplier=self.config.pool_multiplier,
            far_multiplier=self.config.far_multiplier,
            history_window=self.config.history_window,
            not_interested_factor=self.config.not_interested_factor,
            not_interested_floor=self.config.not_interested_floor,
            channel_suppression_factor=self.config.channel_suppression_factor,
            channel_suppression_floor=self.config.channel_suppression_floor,
            impression_decay=self.config.impression_decay,
            popularity_weight=self.config.popularity_weight,
            scorer=self.config.scorer,
        )

        self._step_count = 0
        self._current_video_row: int = 0
        self._current_slate: np.ndarray = np.full(n_slots, -1, dtype=int)
        self._history: list[HistoryEntry] = []
        #: Rows shown in any slate for the current video since the last
        #: watch (including the one on screen), excluded from the next
        #: continuation so lazy loading always surfaces new items, and
        #: counted against ``max_suggestions`` (see module docstring).
        self._shown_rows_since_watch: set[int] = set()
        #: Resolved cap on total items shown per current video before giving up.
        #: ``None`` in config means "always exactly 4 full slates".
        self.max_suggestions: int = (
            self.config.max_suggestions
            if self.config.max_suggestions is not None
            else n_slots * 4
        )

    # -- gymnasium API -----------------------------------------------------

    def reset(
        self, *, seed: Optional[int] = None, options: Optional[dict[str, Any]] = None
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        super().reset(seed=seed if seed is not None else self.config.seed)
        self.funnel.rng = self.np_random
        options = options or {}
        if not options.get("keep_suppression", False):
            self.funnel.reset_suppression()
        self._step_count = 0
        self._shown_rows_since_watch = set()

        if "start_row" in options:
            self._current_video_row = int(options["start_row"])
        else:
            # Cold start: no watch history yet, so the first slate (and its
            # anchor video) comes from popularity, Covington et al.'s
            # demographic-prior stand-in for new users.
            popularity_pick = self.corpus.sample_rows(
                1, rng=self.np_random, weights=self.corpus.popularity
            )
            self._current_video_row = (
                int(popularity_pick[0]) if len(popularity_pick) else int(self.np_random.integers(0, len(self.corpus)))
            )

        if "start_history" in options:
            # Continuation reset, NOT a cold start: the slate is built from
            # this history's profile embedding (i.e. an actual neighborhood
            # of whatever's in it), same as mid-episode, rather than from
            # cold-start popularity -- even though suppression/impressions
            # above still reset like any other new episode (unless
            # keep_suppression). Typical use:
            # resuming at the same video after giving up scrolling, instead
            # of jumping to an unrelated popularity-sampled random item.
            self._history = [(int(row), float(fraction)) for row, fraction in options["start_history"]]
        else:
            self._history = []

        self._rebuild_slate()
        self._shown_rows_since_watch = {
            int(r) for r in self._current_slate if int(r) != -1
        }
        obs = self._get_obs()
        info = self._get_info(clicked_id=None, action=None, invalid=False, context=None)
        return obs, info

    def step(
        self, action: int
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        if not self.action_space.contains(action):
            raise ValueError(f"invalid action {action!r} for action_space {self.action_space}")

        n_slots = self.config.slate_size
        action_type, position = divmod(int(action), n_slots)
        item_row = int(self._current_slate[position])
        invalid = item_row == -1

        video_before = self._current_video_row
        clicked_id: Optional[str] = None
        watch_fraction: Optional[float] = None
        is_watch = action_type in (ACTION_WATCH_HALF, ACTION_WATCH_FULL)
        is_not_interested = action_type == ACTION_NOT_INTERESTED
        is_no_channel = action_type == ACTION_NO_CHANNEL

        watched_row: Optional[int] = None
        if not invalid:
            if is_watch:
                watch_fraction = WATCH_FRACTIONS[action_type]
                self._current_video_row = item_row
                clicked_id = self.corpus.id_at(item_row)
                self._history.append((item_row, watch_fraction))
                watched_row = item_row
            elif is_not_interested:
                self.funnel.apply_not_interested(item_row)
            elif is_no_channel:
                self.funnel.apply_no_channel(item_row)

        # Shown-but-not-watched demotion (Covington et al., sec. 4.1): every
        # item that was in the slate this step and wasn't the one watched
        # gets its impression counter bumped, regardless of action type.
        self.funnel.record_impressions(self._current_slate, watched_row)

        picked_video = is_watch and not invalid
        suggestions_exhausted = False
        if picked_video:
            # New current video: a fresh scroll session starts, with its own
            # budget of lazy-loaded continuation items.
            self._shown_rows_since_watch = set()
        else:
            # Nothing was selected to play this step (a negative-feedback
            # mark, or an invalid click on a padding slot): the slate
            # already on screen was already counted (in reset()/the
            # previous step), so just check whether its budget is spent.
            suggestions_exhausted = len(self._shown_rows_since_watch) >= self.max_suggestions

        if suggestions_exhausted:
            # Lazy-load budget spent on this video with nothing picked: stop
            # serving new slates, same as a viewer who gives up scrolling.
            pass
        else:
            self._rebuild_slate(banned_rows=self._shown_rows_since_watch)
            self._shown_rows_since_watch.update(
                int(r) for r in self._current_slate if int(r) != -1
            )
        self._step_count += 1

        context = {
            "video_id_before": self.corpus.id_at(video_before),
            "action": action,
            "action_type": action_type,
            "position": position,
            "clicked_id": clicked_id,
            "watch_fraction": watch_fraction,
            "is_watch": bool(is_watch and not invalid),
            "is_not_interested": bool(is_not_interested and not invalid),
            "is_no_channel": bool(is_no_channel and not invalid),
            "invalid_action": invalid,
            "masked_count": len(self.funnel.suppressed_rows()),
            "suggestions_exhausted": suggestions_exhausted,
        }
        reward = self.config.reward_fn(context)

        terminated = False
        if self.config.terminate_on_starvation:
            pool = self.funnel.candidate_generation(self._history, set())
            terminated = len(pool) < n_slots

        truncated = suggestions_exhausted or self._step_count >= self.config.horizon

        obs = self._get_obs()
        info = self._get_info(clicked_id=clicked_id, action=action, invalid=invalid, context=context)
        return obs, reward, terminated, truncated, info

    @property
    def history(self) -> list[HistoryEntry]:
        """Copy of the watch history, ``[(row, watch_fraction), ...]``, oldest
        first. Pass it as ``start_history`` to :meth:`reset` to resume at the
        same video with the same profile (the recommender itself only uses
        the last ``history_window`` entries)."""
        return list(self._history)

    def request_continuation(self) -> tuple[dict[str, np.ndarray], bool]:
        """Serve the next lazy-loaded continuation slate for the SAME current
        video, WITHOUT taking a step (no action, no reward, no step count).

        Same scroll mechanic described in the module docstring, but as an
        explicit request instead of only ever happening as a side effect of a
        non-watch :meth:`step`. A wrapper that reveals the slate one suggestion
        at a time (a cascade/sequential browsing interface, where "not stopping
        on this thumbnail" simply shows the next one) needs some way to ask for
        the next page once its cursor runs past the last item on screen. Going
        through a negative-feedback action instead would conflate "I don't want
        this" with "keep scrolling", and would apply funnel suppression the
        viewer never asked for.

        Semantics, mirroring what :meth:`step` does to the slate on a non-watch
        action:

        - The page being left behind is recorded as impressions (shown and not
          watched, Covington et al. sec. 4.1) before being replaced, so every
          slate that reaches the screen is demoted exactly once, whether it is
          abandoned through here or acted on in :meth:`step`.
        - The new slate excludes every row already shown since the last watch,
          and the newly shown rows count against ``max_suggestions``.
        - NO suppression is applied: scrolling past an item is not negative
          feedback.
        - ``reward_fn`` is NOT called and the step counter is NOT incremented.
          This is a transition the environment performs on request, not one of
          the episode's decisions, so it never consumes episode ``horizon``.

        Returns ``(obs, exhausted)``. ``exhausted`` is ``True`` when this
        current video's ``max_suggestions`` budget is already spent: no new
        slate is served and the observation is unchanged. The caller should
        then end the episode as ``truncated`` (the viewer gave up scrolling),
        exactly like :meth:`step` does in that same situation -- NOT as
        ``terminated``, which is reserved for the environment's own terminal
        dynamics (an exhausted candidate pool).
        """
        if len(self._shown_rows_since_watch) >= self.max_suggestions:
            return self._get_obs(), True

        self.funnel.record_impressions(self._current_slate, None)
        self._rebuild_slate(banned_rows=self._shown_rows_since_watch)
        self._shown_rows_since_watch.update(
            int(r) for r in self._current_slate if int(r) != -1
        )
        return self._get_obs(), False

    def mark_item(
        self, item_row: int, action_type: int
    ) -> tuple[dict[str, np.ndarray], bool]:
        """Apply negative feedback to ONE item WITHOUT consuming a decision.

        Same "free" mechanics as :meth:`request_continuation` (no
        ``reward_fn`` call, no ``_step_count`` increment), plus the funnel
        suppression a real feedback mark needs. Added so a sequential/
        cascade interface (``curiosity_yt_agents/wrappers/cascade_scan.py``)
        can let a viewer reject several different suggestions while
        scrolling the SAME browsing session, instead of :meth:`step` being
        the only way to mark one -- which forces a full decision (reward,
        step count, brand-new page) after every single mark, as if
        disliking one card were the same event as watching something. A
        real viewer can tap "not interested" on more than one card without
        the whole feed reloading like that.

        ``action_type`` must be :data:`ACTION_NOT_INTERESTED` or
        :data:`ACTION_NO_CHANNEL`; watching has no "free" variant -- picking
        something to watch IS the one terminal decision of a scroll.

        Still rebuilds the slate (mirrors :meth:`request_continuation`), so
        a transition-based reward model downstream still sees a real state
        change to score for this action; only the episode/decision
        bookkeeping is skipped, not the environment's own response.

        Returns ``(obs, exhausted)``, exactly like
        :meth:`request_continuation`; the caller turns ``exhausted`` into
        ``truncated``, never ``terminated``.
        """
        self.apply_feedback(item_row, action_type)

        if len(self._shown_rows_since_watch) >= self.max_suggestions:
            return self._get_obs(), True

        self.funnel.record_impressions(self._current_slate, None)
        self._rebuild_slate(banned_rows=self._shown_rows_since_watch)
        self._shown_rows_since_watch.update(
            int(r) for r in self._current_slate if int(r) != -1
        )
        return self._get_obs(), False

    def apply_feedback(self, item_row: int, action_type: int) -> None:
        """Record negative feedback on ONE item and change nothing else.

        Only the recommender's suppression is applied ("Not interested" /
        "Don't recommend channel", same effect as the corresponding
        :meth:`step` action): the slate on screen stays exactly as it is, no
        ``reward_fn`` call, no step count, no impressions. The marks take
        effect the next time a slate is built.

        For interfaces where the viewer decides on the WHOLE slate at once
        (mark several items, then watch one): call this once per marked item,
        then :meth:`step` with the watch action. Rebuilding the slate after
        each mark (what :meth:`mark_item` does) would shift the items the
        viewer is still deciding about.

        ``action_type`` must be :data:`ACTION_NOT_INTERESTED` or
        :data:`ACTION_NO_CHANNEL`.
        """
        if action_type == ACTION_NOT_INTERESTED:
            self.funnel.apply_not_interested(item_row)
        elif action_type == ACTION_NO_CHANNEL:
            self.funnel.apply_no_channel(item_row)
        else:
            raise ValueError(
                f"apply_feedback only accepts feedback action types, got {action_type}"
            )

    # -- helpers -------------------------------------------------------------

    def _rebuild_slate(self, banned_rows: Optional[set[int]] = None) -> None:
        candidates = self.funnel.candidate_generation(
            self._history, banned_rows=banned_rows if banned_rows is not None else set()
        )
        self._current_slate = self.funnel.rank(
            self._history, candidates, self.config.slate_size
        )

    def _get_obs(self) -> dict[str, np.ndarray]:
        n_slots = self.config.slate_size
        embedding_dim = self.corpus.embedding_dim

        slate_ids = self._current_slate.astype(np.int64)
        slate_mask = (slate_ids != -1).astype(np.float32)
        slate_embeddings = np.zeros((n_slots, embedding_dim), dtype=np.float32)
        for i, row in enumerate(slate_ids):
            if row != -1:
                slate_embeddings[i] = self.corpus.embedding_by_row(int(row))

        slates_used_frac = min(1.0, len(self._shown_rows_since_watch) / self.max_suggestions)

        return {
            "video_embedding": self.corpus.embedding_by_row(self._current_video_row).astype(np.float32),
            "video_id": np.array([self._current_video_row], dtype=np.int64),
            "slate_embeddings": slate_embeddings,
            "slate_ids": slate_ids,
            "slate_mask": slate_mask,
            "slates_used_frac": np.array([slates_used_frac], dtype=np.float32),
        }

    def _get_info(
        self,
        clicked_id: Optional[str],
        action: Optional[int],
        invalid: bool,
        context: Optional[dict[str, Any]],
    ) -> dict[str, Any]:
        slate_paths = [
            self.corpus.path_of_row(int(r)) if r != -1 else None for r in self._current_slate
        ]
        slate_string_ids = [
            self.corpus.id_at(int(r)) if r != -1 else None for r in self._current_slate
        ]
        return {
            "clicked_id": clicked_id,
            "masked_count": len(self.funnel.suppressed_rows()),
            "current_cluster": self.corpus.cluster_of_row(self._current_video_row),
            "current_channel": self.corpus.channel_of_row(self._current_video_row),
            "video_path": self.corpus.path_of_row(self._current_video_row),
            "slate_paths": slate_paths,
            "slate_ids": slate_string_ids,
            "history_length": len(self._history),
            "action": action,
            "action_type": None if context is None else context["action_type"],
            "watch_fraction": None if context is None else context["watch_fraction"],
            "invalid_action": invalid,
            "suggestions_shown_since_watch": len(self._shown_rows_since_watch),
            "suggestions_exhausted": False if context is None else context["suggestions_exhausted"],
        }
