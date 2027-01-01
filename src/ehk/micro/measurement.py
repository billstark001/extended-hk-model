"""Validated snapshot and saved-run adapters for native group/bridge measurements.

Go owns detection and lifecycle definitions. Builds, transports and defaults
belong to ``ehk.micro.probe``. Explicit snapshot cohorts are diagnostic inputs,
not persistent detected groups. Collection readers and estimators belong to
``ehk.bridges``; this module never reconstructs those definitions in Python.
"""

from __future__ import annotations

import math
import operator
from typing import Mapping

from smp_bindings.probe import CollectionSpec, OutputSpec, analyze_run

from ehk.micro.probe import runtime


def _is_boolean(value):
    # Covers Python bool and NumPy boolean scalars/0-D values without importing
    # NumPy into this thin adapter merely to validate an input type.
    return isinstance(value, bool) or getattr(getattr(value, "dtype", None), "kind", None) == "b"


def _positive_finite(value, name, *, zero=False):
    if _is_boolean(value):
        raise ValueError(f"{name} must be numeric, not boolean")
    value = float(value)
    if not math.isfinite(value) or value < 0 or (not zero and value == 0):
        raise ValueError(f"{name} must be finite and " + ("nonnegative" if zero else "positive"))
    return value


def exact_integer(value, name, *, minimum=None):
    try:
        if _is_boolean(value):
            raise TypeError
        result = operator.index(value)
    except TypeError as error:
        raise ValueError(f"{name} must be an integer, without truncation") from error
    if minimum is not None and result < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return int(result)


def normalize_opinions(opinions):
    values = []
    for v in opinions:
        if _is_boolean(v) or getattr(v, "ndim", 0) != 0:
            raise ValueError("opinions must be a finite one-dimensional sequence")
        value = float(v)
        if not math.isfinite(value):
            raise ValueError("opinions must be finite")
        values.append(value)
    if not values:
        raise ValueError("opinions cannot be empty")
    return values


def normalize_edges(edges, population):
    normalized = []
    seen = set()
    for edge in edges:
        if len(edge) != 2:
            raise ValueError("each directed edge needs two IDs")
        a, b = [exact_integer(v, "edge ID", minimum=0) for v in edge]
        if a >= population or b >= population or a == b:
            raise ValueError("edge IDs must be distinct and in population range")
        if (a, b) in seen:
            raise ValueError("duplicate directed edge")
        seen.add((a, b))
        normalized.append((a, b))
    return normalized


def normalize_posts(posts, population, *, allow_value_only=False):
    if posts is None:
        return None
    if len(posts) != population:
        raise ValueError("posts require one slot per holder; use None for missing slots")
    result = []
    for post in posts:
        if post is None:
            result.append(None)
            continue
        if not isinstance(post, Mapping):
            if not allow_value_only:
                raise ValueError("post slots must be mappings or None")
            post = dict(author=-1, step=-1, opinion=post)
        value = post.get("opinion", post.get("Opinion"))
        if value is None:
            result.append(None)
            continue
        if _is_boolean(value):
            raise ValueError("post opinions must be numeric, not boolean")
        value = float(value)
        if not math.isfinite(value):
            raise ValueError("post opinions must be finite or a missing slot")
        author = post.get("author", post.get("AgentID", post.get("agent_id", -1)))
        step = post.get("step", post.get("Step", post.get("origin_step", -1)))
        result.append(
            dict(
                author=exact_integer(-1 if author is None else author, "post author"),
                step=exact_integer(-1 if step is None else step, "post origin step", minimum=-1),
                opinion=value,
            )
        )
    return result


def group_options(epsilon, config=None):
    epsilon = _positive_finite(epsilon, "epsilon")
    mapping = (
        "min_core",
        "valley",
        "half",
        "grid_cells",
        "confirm",
        "exit",
        "jaccard_min",
        "lineage_overlap",
        "min_bandwidth_support",
    )
    if config:
        if config.get("kind", "kde") != "kde":
            raise ValueError("Only native KDE group detection is supported")
        unknown = set(config) - set(mapping) - {"name", "kind", "h_factor", "bandwidth"}
        if unknown:
            raise ValueError("Unknown group configuration fields: " + ", ".join(sorted(unknown)))
    options = dict(runtime.defaults(epsilon)["group_options"])
    if config:
        options.update({k: config[k] for k in mapping if k in config})
        if "h_factor" in config:
            options["bandwidth"] *= _positive_finite(config["h_factor"], "h_factor")
        if "bandwidth" in config:
            options["bandwidth"] = _positive_finite(config["bandwidth"], "bandwidth")
    return options


def detect_cores(opinions, epsilon=0.45, config=None):
    x = normalize_opinions(opinions)
    options = group_options(epsilon, config)
    response = runtime.request(
        dict(version=1, epsilon=epsilon, measurements=["groups"], groups=options, states=[dict(step=0, opinions=x)])
    )
    detection = response["results"][0]["groups"]["detection"]
    detection.update(
        name=(config or {}).get("name", "kde_base"), kind="kde", config=dict(config or {}), definition_version=2
    )
    return detection


def measure_snapshot(
    opinions,
    edges,
    posts,
    *,
    epsilon=0.45,
    cores=None,
    pairs=None,
    guard=0.0,
    middle_margin=0.0,
    config=None,
    step=None,
    branch_sides=False,
):
    """One-frame diagnostic; explicit cohorts do not imply persistent groups."""
    x = normalize_opinions(opinions)
    edges = normalize_edges(edges, len(x))
    posts = normalize_posts(posts, len(x))
    guard = _positive_finite(guard, "guard", zero=True)
    middle_margin = _positive_finite(middle_margin, "middle_margin", zero=True)
    epsilon = _positive_finite(epsilon, "epsilon")
    if not isinstance(branch_sides, bool):
        raise ValueError("branch_sides must be boolean")
    if guard >= epsilon:
        raise ValueError("guard must be smaller than epsilon")
    if pairs is not None and cores is None:
        raise ValueError("explicit pairs require explicit cores")
    ids = {}
    members = []
    used = set()
    if cores is not None:
        if len(cores) < 2:
            raise ValueError("explicit cores require at least two disjoint nonempty cohorts; use None for detection")
        for i, core in enumerate(cores):
            core_id = exact_integer(core["id"], "core ID", minimum=0)
            if core_id in ids:
                raise ValueError("duplicate core ID")
            ids[core_id] = i + 1
            group = [exact_integer(v, "core member ID", minimum=0) for v in core["members"]]
            if not group or len(set(group)) != len(group) or any(v >= len(x) or v in used for v in group):
                raise ValueError("core members must be nonempty, unique, disjoint and in range")
            used.update(group)
            members.append(group)
    fixed = None
    if pairs is not None:
        if not len(pairs):
            raise ValueError("empty explicit pair selection is ambiguous; it cannot mean all pairs")
        fixed = []
        seen = set()
        for pair in pairs:
            if len(pair) != 2:
                raise ValueError("each pair needs two core IDs")
            a, b = [exact_integer(v, "pair core ID", minimum=0) for v in pair]
            if a == b or a not in ids or b not in ids or tuple(sorted((a, b))) in seen:
                raise ValueError("pair references must be unique, distinct, known core IDs")
            seen.add(tuple(sorted((a, b))))
            fixed.append([ids[a], ids[b]])
    if step is None:
        step = max([0] + [p["step"] for p in posts or [] if p is not None])
    step = exact_integer(step, "snapshot step", minimum=0)
    if any(p["step"] > step for p in posts or [] if p is not None):
        raise ValueError("post origin lies after snapshot step")
    adjacency = {i: {} for i in range(len(x))}
    for a, b in edges:
        adjacency[a][b] = {}
    state = dict(
        step=step,
        opinions=x,
        graph=dict(directed=True, nodes={i: {} for i in range(len(x))}, adjacency=adjacency, graph={}),
    )
    if posts is not None:
        state["posts"] = {
            i: [dict(AgentID=p["author"], Step=p["step"], Opinion=p["opinion"])]
            for i, p in enumerate(posts)
            if p is not None
        }
    options = group_options(epsilon, config)
    options["confirm"] = 1
    bridge_options = dict(
        runtime.defaults(epsilon)["bridge_options"],
        guard=guard,
        middle_margin=middle_margin,
        detail_output=True,
        branch_sides=branch_sides,
    )
    if fixed is not None:
        bridge_options["fixed_pairs"] = fixed
    request = dict(
        version=1,
        epsilon=epsilon,
        measurements=["groups", "bridges"],
        groups=options,
        bridges=bridge_options,
        states=[state],
    )
    if cores is not None:
        request["bridge_cores"] = members
    return runtime.request(request)


def analyze_simulation(
    directory,
    *,
    collection: CollectionSpec | Mapping,
    epsilon=0.45,
    metadata=None,
    end=None,
    output_stride=10,
    guard=0.0,
    middle_margin=0.0,
    source_compatibility="",
    branch_sides=False,
    output_directory=None,
    archive_native=False,
    output_metadata=None,
):
    """Observe densely and retain the explicitly selected bridge products.

    With output_directory, Go streams selected products to SQLite and returns
    a small receipt. Native response archiving is independent of collection.
    """
    epsilon = _positive_finite(epsilon, "epsilon")
    guard = _positive_finite(guard, "guard", zero=True)
    middle_margin = _positive_finite(middle_margin, "middle_margin", zero=True)
    if not isinstance(branch_sides, bool):
        raise ValueError("branch_sides must be boolean")
    if guard >= epsilon:
        raise ValueError("guard must be smaller than epsilon")
    output_stride = exact_integer(output_stride, "output_stride", minimum=1)
    if end is not None:
        end = exact_integer(end, "end", minimum=0)
    if type(archive_native) is not bool:
        raise ValueError("archive_native must be boolean")
    if output_directory is None and (archive_native or output_metadata is not None):
        raise ValueError("archive_native/output_metadata require output_directory")
    # The native probe resolves an omitted profile to the full audit.
    if isinstance(collection, CollectionSpec):
        profile = collection.profile
    elif isinstance(collection, Mapping):
        profile = collection.get("profile")
    else:
        raise ValueError("collection must be a CollectionSpec or mapping")
    if not isinstance(profile, str) or not profile.strip():
        raise ValueError("collection requires an explicit profile")
    output = (
        None
        if output_directory is None
        else OutputSpec(directory=output_directory, archive_native=archive_native, metadata=output_metadata)
    )
    options = dict(
        runtime.defaults(epsilon)["bridge_options"], guard=guard, middle_margin=middle_margin, branch_sides=branch_sides
    )
    return runtime.execute(
        lambda client: analyze_run(
            directory,
            epsilon=epsilon,
            metadata=metadata,
            bridges=options,
            end=end,
            output_stride=output_stride,
            source_compatibility=source_compatibility,
            client=client,
            collection=collection,
            output=output,
        )
    )


def channel_ledger(response, channel="U", *, side=None):
    """Expose a native lifecycle table, without deriving branches from U roles.

    ``side=None`` selects independent any-side histories. Optional side 0/1
    histories are pair-only. S means physical support, not structural-only.
    Older v2 responses report unsupported branches with unavailable tables.
    """
    names = {
        "U": "union",
        "S": "structural",
        "O": "opinion",
        "P": "post",
        "structural": "structural",
        "opinion": "opinion",
        "post": "post",
    }
    if channel not in names:
        raise ValueError("channel must be U, S, O, P or its native branch name")
    if side is not None and (type(side) is not int or side not in (0, 1)):
        raise ValueError("side must be None, 0 or 1")
    output = response.get("output")
    if output:
        from ehk.bridges.store import Reader

        code = {"union": "U", "opinion": "O", "post": "P", "structural": "S"}[names[channel]]
        if code == "U" and side is not None:
            raise ValueError("The primary U ledger has no separate side histories")
        with Reader(output["directory"]) as store:
            selection = store.selection
            bridge_options = store.metadata.get("analysis", {}).get("bridge_options")
            supported = (
                isinstance(bridge_options, Mapping)
                and store.metadata["branch_ledger_version"] == 1
                and code in selection["channels"]
                and (
                    side is None
                    or "pair" in selection["scopes"]
                    and (store.metadata.get("analysis", {}).get("bridge_options") or {}).get("branch_sides")
                )
            )
            result = dict(
                channel="U" if code == "U" else names[channel],
                side=side,
                supported=bool(supported),
                branch_ledger_version=store.metadata.get("branch_ledger_version"),
                collection=selection,
                events_available=bool(supported and (store.has_product("events") or store.has_product("conversions"))),
                episodes_available=bool(supported and store.has_product("episodes")),
            )
            for target, product in (("events", "events"), ("episodes", "episodes"), ("summaries", "summaries")):
                available = supported and (
                    result["events_available"] if target == "events" else store.has_product(product)
                )
                result[target] = list(store.rows(target, channel=code, side=side)) if available else None
            return result
    analysis = response.get("analysis") or {}
    if analysis.get("definition_version") != 2:
        raise ValueError("Lifecycle views require native definition v2")
    native = names[channel]
    if native == "union" and side is not None:
        raise ValueError("The primary U ledger has no separate side histories")
    version = analysis.get("branch_ledger_version")
    # Groups-only analysis uses definition v2 too. BridgeOptions is emitted
    # only when a bridge observer ran, including old U-only v2 responses.
    measured = isinstance(analysis.get("bridge_options"), Mapping)
    supported = measured and (native == "union" or type(version) is int and version == 1)
    selection = analysis.get("collection")
    if selection is not None:
        code = {"union": "U", "opinion": "O", "post": "P", "structural": "S"}[native]
        supported = supported and code in selection["channels"]
    if version is not None and (type(version) is not int or version != 1):
        raise ValueError("Unsupported branch ledger version")
    if side is not None and (analysis.get("bridge_options") or {}).get("branch_sides") is not True:
        supported = False
    if side is not None and selection is not None and "pair" not in selection["scopes"]:
        supported = False
    result = dict(
        channel="U" if native == "union" else native,
        side=side,
        supported=supported,
        branch_ledger_version=analysis.get("branch_ledger_version"),
        events_available=supported and analysis.get("events_included") is not False,
        episodes_available=supported and analysis.get("episodes_included") is not False,
    )
    if selection is not None:
        result["collection"] = selection
    for target, primary, branch in (
        ("events", "bridge_events", "branch_events"),
        ("episodes", "bridge_episodes", "branch_episodes"),
        ("summaries", "summaries", "branch_summaries"),
    ):
        if (
            not supported
            or target == "events"
            and not result["events_available"]
            or target == "episodes"
            and not result["episodes_available"]
            or selection is not None
            and target == "summaries"
            and "summaries" not in selection["products"]
        ):
            result[target] = None
        elif native == "union":
            result[target] = list(analysis.get(primary) or [])
        else:
            result[target] = [
                r for r in analysis.get(branch) or [] if r.get("channel") == native and r.get("side") == side
            ]
    if not supported:
        result["reason"] = (
            "Bridge lifecycle ledger was not measured in this response"
            if not measured
            else "Optional pair-side branch ledger was not enabled"
            if side is not None
            else "Independent branch ledger is unavailable in this response"
        )
    return result
