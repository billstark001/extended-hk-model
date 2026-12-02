"""Optional lifecycle analysis from selected SQLite episode products."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

from common.io.json import atomic_json, read_json, sha
from common.io.tables import write_csv
from common.storage.tables import write_tables
from ehk.bridges.statistics import CHANNELS, ratio
from experiments.paper.reposting.natural_evolution.fixed_subset.plots import certified_pathways


def _intersection(left, right):
    total = 0
    for holder in left.keys() & right.keys():
        a, b = sorted(left[holder]), sorted(right[holder])
        i = j = 0
        while i < len(a) and j < len(b):
            total += max(0, min(a[i][1], b[j][1]) - max(a[i][0], b[j][0]))
            if a[i][1] <= b[j][1]:
                i += 1
            else:
                j += 1
    return total


def episode_tables(
    scan,
    *,
    channels=CHANNELS,
    plan_path=None,
    labels_path=None,
    label_receipt_path=None,
    matched_plan_path=None,
    matched_identity_receipt_path=None,
):
    """Validate full episode integrals without inventing deaths at censoring."""
    from ehk.bridges.store import Reader, UnavailableProductError

    scan = Path(scan)
    manifest = read_json(scan / "scan_manifest.json")
    identities, certification = certified_pathways(
        manifest["selected"],
        plan_path=plan_path,
        labels_path=labels_path,
        label_receipt_path=label_receipt_path,
        matched_plan_path=matched_plan_path,
        matched_identity_receipt_path=matched_identity_receipt_path,
    )
    metrics, overlaps, durations = [], [], []
    for key, identity in sorted(identities.items()):
        directory = scan / "runs" / "__".join(key)
        with Reader(directory) as store:
            if not store.has_product("episodes"):
                raise UnavailableProductError(
                    "Episode analysis requires a collection selecting episodes (lifecycle or audit profile)"
                )
            channel_data = {}
            for channel in channels:
                summaries = list(store.summaries(channel=channel, scope="union", side=None))
                parents = {row["epoch"]: row for row in summaries}
                counts = Counter()
                intervals = defaultdict(list)
                histogram = Counter()
                for episode in store.episodes(channel=channel, scope="union", side=None):
                    parent = parents.get(episode["epoch"])
                    start, end = episode["observed_start"], episode["observation_end"]
                    if parent is None or not parent["start"] <= start <= end <= parent["end"]:
                        raise ValueError("episode lies outside its original epoch")
                    left, right = episode["left_censored"], episode["right_censored"]
                    if (
                        left
                        and episode["start"] is not None
                        or not left
                        and episode["start"] != start
                        or right
                        and episode["end"] is not None
                        or not right
                        and episode["end"] != end
                    ):
                        raise ValueError("episode boundaries contradict censoring flags")
                    duration = end - start
                    counts.update(
                        episodes=1,
                        active_holder_rounds=duration,
                        left_censored=int(left),
                        right_censored=int(right),
                        complete_lifetimes=int(not left and not right),
                    )
                    histogram[duration, left, right] += 1
                    if duration:
                        intervals[episode["holder"]].append((start, end))
                for values in intervals.values():
                    ordered = sorted(values)
                    if any(b[0] < a[1] for a, b in zip(ordered, ordered[1:])):
                        raise ValueError("holder has overlapping union episodes")
                expected = {
                    field: sum(row[field] for row in summaries)
                    for field in (
                        "initial_present",
                        "formations",
                        "losses",
                        "regenerations",
                        "censored_episodes",
                        "active_holder_rounds",
                        "known_holder_rounds",
                        "never_seen_holder_rounds",
                        "seen_inactive_holder_rounds",
                    )
                }
                if (
                    counts["active_holder_rounds"] != expected["active_holder_rounds"]
                    or counts["episodes"]
                    != expected["initial_present"] + expected["formations"] + expected["regenerations"]
                    or counts["episodes"] - counts["right_censored"] != expected["losses"]
                    or counts["right_censored"] != expected["censored_episodes"]
                    or counts["left_censored"] != expected["initial_present"]
                ):
                    raise ValueError("episode conservation differs from native epoch summaries")
                W = sum(row["end"] - row["start"] for row in summaries)
                metrics.append(
                    dict(
                        identity,
                        channel=channel,
                        observed_native_rounds=W,
                        population=store.population,
                        episodes=counts["episodes"],
                        left_censored_episodes=counts["left_censored"],
                        right_censored_episodes=counts["right_censored"],
                        complete_lifetimes=counts["complete_lifetimes"],
                        unknown_holder_rounds=store.population * W - expected["known_holder_rounds"],
                        **expected,
                        mean_observed_duration=ratio(counts["active_holder_rounds"], counts["episodes"], 1.0),
                        formation_density_per1000=ratio(expected["formations"], expected["never_seen_holder_rounds"]),
                        loss_density_per1000=ratio(expected["losses"], expected["active_holder_rounds"]),
                        regeneration_density_per1000=ratio(
                            expected["regenerations"], expected["seen_inactive_holder_rounds"]
                        ),
                    )
                )
                for (duration, left, right), count in sorted(histogram.items()):
                    durations.append(
                        dict(
                            dataset=key[0],
                            run_id=key[1],
                            channel=channel,
                            observed_duration=duration,
                            left_censored=left,
                            right_censored=right,
                            episodes=count,
                        )
                    )
                channel_data[channel] = dict(intervals=intervals, active=counts["active_holder_rounds"])
            if "O" in channel_data and "P" in channel_data:
                opinion, post = channel_data["O"], channel_data["P"]
                both = _intersection(opinion["intervals"], post["intervals"])
                if "U" in channel_data and opinion["active"] + post["active"] - both != channel_data["U"]["active"]:
                    raise ValueError("known-active opinion/post episode union differs from U")
                overlaps.append(
                    dict(
                        identity,
                        opinion_holder_rounds=opinion["active"],
                        post_holder_rounds=post["active"],
                        both_holder_rounds=both,
                        opinion_only_holder_rounds=opinion["active"] - both,
                        post_only_holder_rounds=post["active"] - both,
                        opinion_only_share=ratio(opinion["active"] - both, opinion["active"], 1.0),
                        post_only_share=ratio(post["active"] - both, post["active"], 1.0),
                    )
                )
    return dict(
        episode_metrics=metrics, episode_duration_counts=durations, opinion_post_overlap=overlaps
    ), certification


def analyze_episodes(
    scan,
    output,
    *,
    channels=CHANNELS,
    export_csv=False,
    plan_path=None,
    labels_path=None,
    label_receipt_path=None,
    matched_plan_path=None,
    matched_identity_receipt_path=None,
):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    tables, certification = episode_tables(
        scan,
        channels=channels,
        plan_path=plan_path,
        labels_path=labels_path,
        label_receipt_path=label_receipt_path,
        matched_plan_path=matched_plan_path,
        matched_identity_receipt_path=matched_identity_receipt_path,
    )
    write_tables(output / "episode_tables.sqlite", tables)
    if export_csv:
        for name, rows in tables.items():
            write_csv(output / (name + ".csv"), rows)
    receipt = dict(
        status="passed",
        table_rows={name: len(rows) for name, rows in tables.items()},
        episode_tables_sha256=sha(output / "episode_tables.sqlite"),
        pathway_certification=certification,
        semantics="Observed spans retain censoring; complete lifetimes exclude both censoring directions; zero risk NA",
        source_sha256=sha(__file__),
        raw_archive_inputs_read=False,
        full_source_scan=False,
    )
    atomic_json(output / "episode_receipt.json", receipt, compact=True)
    return receipt
