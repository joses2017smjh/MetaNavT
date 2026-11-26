"""RAPTOR-style cluster tree (M54, part (d)): cluster, summarise, repeat; then one root.

Sarthi et al. (2024), "RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval", built for documents far
longer than a context window: leaves are embedded, clustered with a Gaussian mixture whose size is chosen by BIC, each
cluster is summarised by an LLM, the summaries are embedded and clustered again, layer after layer. The pins are
app.eval.hier_spec.RAPTOR; its departures from RAPTOR's code are hier_spec.RAPTOR_DEPARTURES (PCA in place of UMAP, one
stage, a K_max cap and a cluster-size eligibility rule, a character cap with a contiguous split, an added root).

`build_cluster_tree(leaves, embed, summarize, params, seed)` takes no question: a tree is built before any question is
ranked, so a summary cannot know the questions (M54 leakage risk 2). `embed(texts)` returns one vector per text (the
caller's memo, so a text is embedded once); `summarize(member_bodies)` returns the cleaned body or None (a failed,
empty or overflowed call: the node is omitted, its children stay; no extractive text is ever substituted). The tree's
structure (node ids, layers, memberships, root, omitted nodes) is fixed once built; other bodies (extractive, paths) are
put on the same object by the caller (app/eval/hier_arms.py), never by rebuilding it.

No fallback: an embedding error or a failed GMM fit at k = 1 raises ClusteringError. A fit that raises or does not
converge at some k >= 2 is skipped and recorded.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np

from app.eval.hier_spec import RAPTOR, get_text


class ClusteringError(RuntimeError):
    """A clustering step that has no declared fallback (a failed fit at k = 1, an embedding of the wrong shape)."""


@dataclass
class ClusterNode:
    node_id: str  # n000, n001, ... in tree order (creation order: layer 1's clusters, then layer 2's, ..., the root last)
    layer: int  # 1 for a cluster of leaves; the root is one layer above the top layer
    label: str  # "cluster" or "corpus" (the root)
    members: list[str]  # "leaf:<i>" (i: the leaf's position in corpus order) or a node id, in member order
    posteriors: list[float] | None  # each member's posterior for this node's component (None: a split group or the root)
    descendant_leaves: list[int]  # corpus order
    context_chars: int  # len(get_text(member bodies))
    events: list[str] = field(default_factory=list)
    body: str | None = None  # the summariser's body (None: omitted)

    @property
    def omitted(self) -> bool:
        return self.body is None

    def structure(self) -> dict[str, Any]:
        return {"id": self.node_id, "layer": self.layer, "label": self.label, "members": list(self.members),
                "descendant_leaves": list(self.descendant_leaves)}


@dataclass
class ClusterTree:
    seed: int
    n_leaves: int
    nodes: list[ClusterNode]
    layers: list[dict[str, Any]]  # per clustered layer: the BIC table, eligibility, chosen k, memberships, cap events
    root: str | None
    stop: str
    params: dict[str, Any]

    def by_id(self) -> dict[str, ClusterNode]:
        return {n.node_id: n for n in self.nodes}

    @property
    def omitted(self) -> list[str]:
        return [n.node_id for n in self.nodes if n.omitted]

    @property
    def present(self) -> list[ClusterNode]:
        return [n for n in self.nodes if not n.omitted]

    def single_cluster(self) -> bool:
        """The final shape is one summary node whose descendants are every leaf (the "structural tie (k = 1)" case)."""
        present = self.present
        return len(present) == 1 and len(present[0].descendant_leaves) == self.n_leaves

    def chosen_k(self) -> list[int]:
        return [layer["chosen_k"] for layer in self.layers]

    def sha256(self) -> str:
        return tree_sha256({"kind": "cluster", "seed": self.seed, "nodes": [n.structure() for n in self.nodes], "root": self.root,
                            "omitted": self.omitted})

    def record(self) -> dict[str, Any]:
        """What trees.json.gz stores for this tree (no bodies; the summaries file holds them)."""
        return {"kind": "cluster", "seed": self.seed, "n_leaves": self.n_leaves, "params": self.params, "layers": self.layers,
                "nodes": [{**n.structure(), "posteriors": n.posteriors, "context_chars": n.context_chars, "events": n.events,
                           "omitted": n.omitted} for n in self.nodes],
                "root": self.root, "omitted": self.omitted, "stop": self.stop, "single_cluster": self.single_cluster(),
                "chosen_k": self.chosen_k(), "tree_sha256": self.sha256()}


def tree_sha256(structure: dict[str, Any]) -> str:
    """sha256 of a tree's canonical JSON (node ids, layers, memberships, root, omitted nodes; never bodies)."""
    return hashlib.sha256(json.dumps(structure, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _unit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2:
        raise ClusteringError(f"embeddings must be a matrix, got shape {x.shape}")
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def reduce(x: np.ndarray, params: dict[str, Any] = RAPTOR) -> tuple[np.ndarray, int]:
    """(PCA projection to d = min(reduction_dimension, n - 2) dimensions with svd_solver="full", d)."""
    from sklearn.decomposition import PCA

    n = x.shape[0]
    d = min(int(params["reduction_dimension"]), n - 2)
    if d < 1:
        raise ClusteringError(f"cannot reduce {n} points (d = n - 2 = {n - 2})")
    return PCA(n_components=d, svd_solver="full").fit_transform(x), d


def k_max(n: int, d: int, params: dict[str, Any] = RAPTOR) -> int:
    """max(1, min(k_cap, floor(n / (d + 1)))): each component has on average at least d + 1 points."""
    return max(1, min(int(params["k_cap"]), n // (d + 1)))


def fit_ks(z: np.ndarray, d: int, ks: Sequence[int], seed: int, params: dict[str, Any] = RAPTOR) -> dict[int, dict[str, Any]]:
    """Fit one GaussianMixture per k: its BIC, hard-cluster sizes, eligibility and posteriors, or why it was skipped."""
    import warnings

    from sklearn.exceptions import ConvergenceWarning
    from sklearn.mixture import GaussianMixture

    out: dict[int, dict[str, Any]] = {}
    for k in ks:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                gm = GaussianMixture(n_components=k, covariance_type=params["covariance_type"], reg_covar=params["reg_covar"],
                                     n_init=params["n_init"], random_state=seed)
                gm.fit(z)
            if not bool(gm.converged_):
                out[k] = {"skipped": "did not converge"}
                continue
            probs = gm.predict_proba(z)
            hard = probs.argmax(axis=1)
            sizes = np.bincount(hard, minlength=k).tolist()
            out[k] = {"bic": float(gm.bic(z)), "sizes": [int(s) for s in sizes],
                      "eligible": k == 1 or all(s >= d + 1 for s in sizes), "probs": probs}
        except Exception as e:  # noqa: BLE001 - a fit that raises at k >= 2 is skipped and recorded (eligibility rule)
            out[k] = {"skipped": f"{type(e).__name__}: {e}"[:200]}
    return out


def choose_k(fits: dict[int, dict[str, Any]]) -> tuple[int | None, int | None]:
    """(the eligible k with minimum BIC, the unconstrained BIC minimum); ties go to the smaller k; None when none fits."""
    fitted = sorted(k for k, f in fits.items() if "bic" in f)
    eligible = [k for k in fitted if fits[k]["eligible"]]
    best = min(eligible, key=lambda k: (fits[k]["bic"], k)) if eligible else None
    free = min(fitted, key=lambda k: (fits[k]["bic"], k)) if fitted else None
    return best, free


def soft_members(probs: np.ndarray, threshold: float) -> list[list[int]]:
    """Per component, the positions whose posterior is at least `threshold`, plus every position whose argmax it is."""
    hard = probs.argmax(axis=1)
    k = probs.shape[1]
    return [[i for i in range(probs.shape[0]) if probs[i, j] >= threshold or hard[i] == j] for j in range(k)]


def _fits_record(fits: dict[int, dict[str, Any]], d: int) -> dict[str, Any]:
    return {"bic": {str(k): f.get("bic") for k, f in sorted(fits.items())},
            "skipped": {str(k): f["skipped"] for k, f in sorted(fits.items()) if "skipped" in f},
            "sizes": {str(k): f.get("sizes") for k, f in sorted(fits.items()) if "sizes" in f},
            "min_size": d + 1,
            "eligible": [k for k, f in sorted(fits.items()) if f.get("eligible")]}


def cluster_layer(x: np.ndarray, seed: int, params: dict[str, Any] = RAPTOR, *, min_k: int = 1) -> dict[str, Any]:
    """One clustering of a layer (or, min_k = 2, of an over-cap cluster's members): PCA, a GMM per k in min_k..K_max
    (min_k = 2: 2..max(2, K_max)), the eligible k with minimum BIC, soft memberships. `chosen_k` is None when no eligible k
    exists (only possible for min_k = 2); a failure at k = 1 raises."""
    z, d = reduce(_unit(x), params)
    n = z.shape[0]
    kmax = k_max(n, d, params)
    ks = list(range(1, kmax + 1)) if min_k == 1 else [k for k in range(2, max(2, kmax) + 1) if k <= n]
    fits = fit_ks(z, d, ks, seed, params)
    if min_k == 1 and "bic" not in fits.get(1, {}):
        raise ClusteringError(f"the GMM fit at k = 1 failed: {fits.get(1)}")
    chosen, free = choose_k(fits)
    rec: dict[str, Any] = {"n": n, "d": d, "k_max": kmax, "ks": ks, **_fits_record(fits, d), "unconstrained_k": free,
                           "chosen_k": chosen}
    if chosen is not None:
        probs = fits[chosen]["probs"]
        rec["posteriors"] = [[float(p) for p in row] for row in probs]
        rec["soft_members"] = soft_members(probs, params["threshold"])
        rec["hard"] = [int(h) for h in probs.argmax(axis=1)]
    return rec


def contiguous_groups(lengths: Sequence[int], cap: int) -> list[list[int]]:
    """The fewest contiguous groups (in order) whose summed lengths fit `cap` (greedy filling is optimal for a contiguous
    partition); a single member longer than the cap forms its own group."""
    groups: list[list[int]] = []
    current: list[int] = []
    total = 0
    for i, n in enumerate(lengths):
        if current and total + n > cap:
            groups.append(current)
            current, total = [], 0
        current.append(i)
        total += n
    if current:
        groups.append(current)
    return groups


def member_length(text: str) -> int:
    """A member's share of get_text: its lines joined by spaces plus the blank line after it."""
    return len(get_text([text]))


def build_cluster_tree(leaves: Sequence[Any], embed: Callable[[list[str]], np.ndarray], summarize: Callable[[list[str]], str | None],
                       params: dict[str, Any] = RAPTOR, seed: int = 0) -> ClusterTree:
    """The cluster tree of `leaves` (Chunk objects, corpus order). Layer by layer: embed the layer's stored texts, reduce,
    fit, choose k, soft-assign, apply the cap, summarise each final group (members' bodies through get_text), next layer;
    then the root."""
    cap = int(params["cap_chars"])
    leaf_text = [str(c.text) for c in leaves]
    nodes: list[ClusterNode] = []
    by_id: dict[str, ClusterNode] = {}
    layers: list[dict[str, Any]] = []

    def body_of(ref: str) -> str:
        return leaf_text[int(ref[5:])] if ref.startswith("leaf:") else str(by_id[ref].body)

    def stored_text(ref: str) -> str:
        if ref.startswith("leaf:"):
            return leaf_text[int(ref[5:])]
        node = by_id[ref]
        return f"{node.label}: {node.body}"

    def leaves_of(ref: str) -> list[int]:
        return [int(ref[5:])] if ref.startswith("leaf:") else by_id[ref].descendant_leaves

    def new_node(layer: int, label: str, members: list[str], posteriors: list[float] | None, events: list[str]) -> ClusterNode:
        desc = sorted({i for m in members for i in leaves_of(m)})
        node = ClusterNode(node_id=f"n{len(nodes):03d}", layer=layer, label=label, members=members, posteriors=posteriors,
                           descendant_leaves=desc, context_chars=len(get_text([body_of(m) for m in members])), events=events)
        bodies = [body_of(m) for m in members]
        node.body = summarize(bodies) or None
        nodes.append(node)
        by_id[node.node_id] = node
        return node

    def embed_refs(refs: list[str]) -> np.ndarray:
        x = np.asarray(embed([stored_text(r) for r in refs]), dtype=np.float64)
        if x.shape[0] != len(refs):
            raise ClusteringError(f"embed returned {x.shape[0]} vectors for {len(refs)} texts")
        return x

    def apply_cap(members: list[str], posteriors: list[float] | None, x: np.ndarray, rec_events: list[dict]) -> list[tuple[list[str], list[float] | None, list[str]]]:
        """[(members, posteriors, events)] for one cluster after the cap rule."""
        lengths = [member_length(body_of(m)) for m in members]
        if sum(lengths) <= cap:
            return [(members, posteriors, [])]
        event: dict[str, Any] = {"members": len(members), "context_chars": sum(lengths), "cap": cap}
        groups: list[tuple[list[str], list[float] | None, list[str]]] = []
        sub = None
        if len(members) >= 3:
            try:
                sub = cluster_layer(x, seed, params, min_k=2)
            except ClusteringError as e:
                event["recluster_error"] = str(e)
                sub = None
        if sub is not None:
            event["recluster"] = {k: v for k, v in sub.items() if k not in ("posteriors",)}
        if sub is None or sub["chosen_k"] is None:
            event["outcome"] = "no eligible k >= 2: contiguous split"
            parts = [(members, None)]
        elif any(len(s) == len(members) for s in sub["soft_members"]):
            event["outcome"] = "the re-clustering left all members in one component: contiguous split"
            parts = [(members, None)]
        else:
            event["outcome"] = f"re-clustered at k = {sub['chosen_k']}"
            parts = [([members[i] for i in s], [sub["posteriors"][i][j] for i in s]) for j, s in enumerate(sub["soft_members"])]
        splits = 0
        for part, post in parts:
            plen = [member_length(body_of(m)) for m in part]
            if sum(plen) <= cap:
                groups.append((part, post, [event["outcome"]]))
                continue
            for g in contiguous_groups(plen, cap):
                splits += 1
                groups.append(([part[i] for i in g], None, [event["outcome"], "contiguous split"]))
        event["contiguous_groups"] = splits
        event["groups"] = len(groups)
        rec_events.append(event)
        return groups

    current = [f"leaf:{i}" for i in range(len(leaves))]
    stop = ""
    single_root: str | None = None
    for layer in range(int(params["num_layers"])):
        if len(current) <= int(params["layer_stop_nodes"]):
            stop = f"layer {layer} has {len(current)} nodes (<= {params['layer_stop_nodes']})"
            break
        x = embed_refs(current)
        rec = cluster_layer(x, seed, params)
        events: list[dict] = []
        finals: list[tuple[list[str], list[float] | None, list[str]]] = []
        for j, positions in enumerate(rec["soft_members"]):
            members = [current[p] for p in positions]
            post = [rec["posteriors"][p][j] for p in positions]
            finals += apply_cap(members, post, x[positions], events)
        rec["cap_events"] = events
        rec["members_per_cluster"] = [len(f[0]) for f in finals]
        rec["layer"] = layer + 1
        rec["refs"] = list(current)
        layers.append(rec)
        made = []
        for members, post, ev in finals:
            label = params["labels"]["root"] if (rec["chosen_k"] == 1 and len(finals) == 1) else params["labels"]["cluster"]
            made.append(new_node(layer + 1, label, members, post, ev))
        if rec["chosen_k"] == 1 and len(finals) == 1:
            single_root = made[0].node_id
            stop = f"k = 1 at layer {layer + 1}: its single cluster is the root"
            current = []
            break
        current = [n.node_id for n in made if not n.omitted]
        if rec["chosen_k"] == 1:
            stop = f"k = 1 at layer {layer + 1} (the cap split it into {len(finals)} nodes)"
            break
        if not current:
            stop = f"every node of layer {layer + 1} is omitted"
            break
    else:
        stop = f"{params['num_layers']} layers"
    root: str | None = single_root
    if root is None and len(current) > 1:
        top_layer = max(0 if r.startswith("leaf:") else by_id[r].layer for r in current)
        node = new_node(top_layer + 1, params["labels"]["root"], list(current), None, ["root over the top layer"])
        root = node.node_id
    elif root is None and len(current) == 1:
        root = current[0]  # the top layer holds one node: it is the tree's top (no root added)
    if root is not None and by_id[root].omitted:
        root = None  # an omitted root: the top layer stays
    record_params = {k: v for k, v in params.items()}
    return ClusterTree(seed=seed, n_leaves=len(leaves), nodes=nodes, layers=_strip_refs(layers), root=root, stop=stop,
                       params=record_params)


def _strip_refs(layers: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The layer records as stored: posteriors rounded to 6 decimals for size (the memberships are stored exactly)."""
    out = []
    for rec in layers:
        r = dict(rec)
        if "posteriors" in r:
            r["posteriors"] = [[round(p, 6) for p in row] for row in r["posteriors"]]
        out.append(r)
    return out


def fixture_k1_context_chars(leaf_texts: Sequence[str]) -> int:
    """len(get_text(every leaf)): the {context} of a k = 1 cluster, printed against the cap by --design-findings."""
    return len(get_text(list(leaf_texts)))
