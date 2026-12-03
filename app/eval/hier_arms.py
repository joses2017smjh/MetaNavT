"""M54, part (d): the trees as the index sees them, the bodies, the collapsed index, the node-to-file rule, H0's routed
wiring, the gate, the reader contexts (P0b included), the guarded leaf loader and the rankings (hier_spec.py says what
may change when).

Two trees per corpus, both over the corpus's own chunks (the P0 leaves):
  - the path tree: app.graph.hierarchy.build_hierarchy's file, folder and corpus nodes, built once; its bodies
    (extractive as built, qwen3.5:27b, or the paths control) are put on that one structure;
  - the cluster tree: app.graph.raptor.build_cluster_tree with qwen3.5:27b bodies (H2); the extractive (H4) and paths
    (K2) bodies are put on H2's finished tree object, so H2, H4 and K2 share every membership and every omitted node.
Every summary node's text is f"{label}: {body}". A summary node is a Chunk with path `__hier__/<tree>/<node id>` (the
node id is opaque: n and a zero-padded index in tree order), byte range 0 to its UTF-8 length, empty search_context,
and it goes into the same InMemoryHybridIndex as the leaves (RAPTOR's collapsed tree: BM25 and the dense leg over leaves
and summary nodes alike, RRF k 60, ungated). Leaves come first, then summary nodes in tree order.

From nodes to gold files (how a routing hit is credited): walk the ranked node list; a leaf contributes its file; a
summary node contributes its descendant files, ordered by their best leaf rank in the same list, then by path for files
whose leaves are not in it; a file already listed is skipped; the list is cut at 50. `expand` is a pure function of the
ranked node list (depth 50) and the node table, so `make hier-rescore` re-derives it from bench/hier alone.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from app.eval import hier_spec as spec

DEPTH = 50  # every ranking is to depth 50 (P0's retrieve_k); the expanded file list is cut at 50
HIER_PREFIX = "__hier__"


# ---------------------------------------------------------------- the guarded leaf loader


class LeafLoaderError(RuntimeError):
    pass


def manifest_paths(files_root: Path) -> list[str]:
    """The file list of the MANIFEST.json beside `files_root` (the fixture's layout: bench/corpus/{files,MANIFEST.json})."""
    from app.eval.index_loader import fixture_manifest

    manifest = fixture_manifest(Path(files_root))
    if manifest is None:
        raise LeafLoaderError(f"no MANIFEST.json beside {Path(files_root).name}/ that lists it")
    return [str(e["path"]) for e in json.loads(manifest.read_text())["files"]]


def load_leaves(files_root: Path) -> tuple[list[Any], dict[str, Any]]:
    """The corpus's chunks (the P0 leaves): load_chunks_with_report(files_root, mtimes="manifest") and nothing above that
    directory. The set of leaf files must equal the MANIFEST's file list, so neither the gold file nor the MANIFEST (which
    sit beside files/, not in it) nor a stray file can become a leaf."""
    from app.eval.index_loader import load_chunks_with_report

    files_root = Path(files_root)
    listed = manifest_paths(files_root)
    try:
        chunks, report = load_chunks_with_report(files_root, mtimes="manifest")
    except ValueError as e:  # the loader refuses a file the MANIFEST does not list
        raise LeafLoaderError(str(e)) from e
    got = {c.path for c in chunks}
    if got != set(listed):
        raise LeafLoaderError(f"leaf files differ from the MANIFEST: {sorted(got ^ set(listed))[:5]}")
    return chunks, report


# ---------------------------------------------------------------- embeddings shared by every row


class MemoEmbedder:
    """Wraps an embedder so a text is encoded once per corpus: the leaves in one call (as the committed P0 did), each new
    summary text once. Every row's index and the clustering read the same vectors."""

    def __init__(self, inner: Any):
        self.inner = inner
        self.name = getattr(inner, "name", type(inner).__name__)
        self.dim = getattr(inner, "dim", None)
        self._memo: dict[str, np.ndarray] = {}
        self.encoded = 0

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        texts = list(texts)
        missing = [t for t in texts if t not in self._memo]  # duplicates kept: the batch is the one the caller asked for
        if missing:
            vecs = np.asarray(self.inner.encode(missing))
            for t, v in zip(missing, vecs):
                self._memo.setdefault(t, v)
            self.encoded += len(missing)
        if not texts:
            return np.zeros((0, self.dim or 0), dtype=np.float32)
        return np.stack([self._memo[t] for t in texts])

    def query_vector(self, question: str) -> np.ndarray:
        """One query, encoded alone (as the committed P0 did through retrieve), through the embedder's query side."""
        from app.retrieval.embedders import encode_queries

        return np.asarray(encode_queries(self.inner, [question]))[0]


# ---------------------------------------------------------------- trees as the index sees them


@dataclass
class SNode:
    tree: str  # path | cluster | cluster-s1 | cluster-s2
    node_id: str
    level: str  # file | folder | corpus (path tree); cluster | corpus (cluster tree)
    label: str
    layer: int
    members: list[str]  # path tree: child node ids or chunk ids; cluster tree: "leaf:<i>" or node ids
    summarised_leaves: list[int]  # the leaves (corpus positions) a body is written from (build_hierarchy's chunk list)
    descendant_leaves: list[int]
    descendant_files: list[str]  # sorted

    @property
    def ref(self) -> str:
        return f"{HIER_PREFIX}/{self.tree}/{self.node_id}"


@dataclass
class Tree:
    name: str
    kind: str  # path | cluster
    nodes: list[SNode]
    omitted: list[str] = field(default_factory=list)  # cluster tree: omitted by H2's summariser, shared by every body
    record: dict[str, Any] = field(default_factory=dict)

    def sha256(self) -> str:
        from app.graph.raptor import tree_sha256

        return tree_sha256({"kind": self.kind, "name": self.name,
                            "nodes": [{"id": n.node_id, "layer": n.layer, "level": n.level, "label": n.label, "members": n.members,
                                       "descendant_leaves": n.descendant_leaves} for n in self.nodes],
                            "root": self.record.get("root"), "omitted": list(self.omitted)})

    def by_id(self) -> dict[str, SNode]:
        return {n.node_id: n for n in self.nodes}


def path_tree(leaves: Sequence[Any]) -> Tree:
    """The as-built path tree: build_hierarchy's file, folder and corpus nodes in its own order (chunk nodes are not
    used: the leaves are the index's own chunks). The summarizer slot only records the chunk list each node receives."""
    from app.graph.hierarchy import build_hierarchy

    position = {c.chunk_id: i for i, c in enumerate(leaves)}
    received: dict[str, list[int]] = {}

    def record(chunks, label):
        received[label] = [position[c.chunk_id] for c in chunks]
        return ""

    built = build_hierarchy(list(leaves), summarizer=record)
    files = [k for k, n in built.items() if n.level == "file"]
    folders = [k for k, n in built.items() if n.level == "folder"]
    order = files + folders + ["__corpus__"]
    nodes: list[SNode] = []
    file_leaves = {f: [position[c] for c in built[f].children] for f in files}
    for i, key in enumerate(order):
        n = built[key]
        label = key if n.level == "file" else (f"folder {key}" if n.level == "folder" else "corpus")
        if n.level == "file":
            desc_files = [key]
        elif n.level == "folder":
            desc_files = list(n.children)
        else:
            desc_files = [f for folder in n.children for f in built[folder].children]
        desc_leaves = sorted(i2 for f in desc_files for i2 in file_leaves[f])
        nodes.append(SNode(tree="path", node_id=f"n{i:03d}", level=n.level, label=label, layer={"file": 1, "folder": 2, "corpus": 3}[n.level],
                           members=list(n.children), summarised_leaves=received[label], descendant_leaves=desc_leaves,
                           descendant_files=sorted(desc_files)))
    tree = Tree(name="path", kind="path", nodes=nodes, record={"root": nodes[-1].node_id, "n_file": len(files), "n_folder": len(folders)})
    tree.record["tree_sha256"] = tree.sha256()
    return tree


def cluster_tree(ct: Any, leaves: Sequence[Any], name: str = "cluster") -> Tree:
    """The SNode view of a raptor.ClusterTree (its structure and omitted nodes; bodies are put on by `bodies_*`)."""
    nodes = []
    for n in ct.nodes:
        nodes.append(SNode(tree=name, node_id=n.node_id, level="corpus" if n.label == "corpus" else "cluster", label=n.label,
                           layer=n.layer, members=list(n.members), summarised_leaves=list(n.descendant_leaves),
                           descendant_leaves=list(n.descendant_leaves),
                           descendant_files=sorted({leaves[i].path for i in n.descendant_leaves})))
    tree = Tree(name=name, kind="cluster", nodes=nodes, omitted=list(ct.omitted), record=ct.record())
    tree.record["tree_sha256"] = tree.sha256()
    return tree


# ---------------------------------------------------------------- bodies on a fixed structure


def extractive_texts(tree: Tree, leaves: Sequence[Any]) -> dict[str, str]:
    """{node id: text}, the as-built extractive_summary output (label prefix included). Path tree: the chunk list
    build_hierarchy passes; cluster tree: the node's descendant leaves in corpus order."""
    from app.graph.hierarchy import extractive_summary

    return {n.node_id: extractive_summary([leaves[i] for i in n.summarised_leaves], n.label) for n in tree.nodes}


def paths_texts(tree: Tree) -> dict[str, str]:
    """{node id: text}: the paths control, the node's descendant file paths, sorted and space-joined (structure and names,
    no content)."""
    return {n.node_id: f"{n.label}: {' '.join(n.descendant_files)}" for n in tree.nodes}


def llm_texts(tree: Tree, bodies: dict[str, str | None]) -> dict[str, str]:
    """{node id: text} for the nodes whose LLM body exists (a node without one is omitted from that row)."""
    return {n.node_id: f"{n.label}: {bodies[n.node_id]}" for n in tree.nodes if bodies.get(n.node_id)}


def llm_context_leaves(tree: Tree, leaves: Sequence[Any]) -> dict[str, list[str]]:
    """Path tree: the member texts of each node's summary prompt (exactly the chunk list build_hierarchy passes)."""
    return {n.node_id: [str(leaves[i].text) for i in n.summarised_leaves] for n in tree.nodes}


# ---------------------------------------------------------------- summary nodes as chunks; the collapsed index


def node_chunk(node: SNode, text: str) -> Any:
    from app.retrieval.types import Chunk

    return Chunk(chunk_id=node.ref, path=node.ref, text=text, start_byte=0, end_byte=len(text.encode("utf-8")),
                 metadata={"kind": "summary", "tree": node.tree, "level": node.level, "children": list(node.members),
                           "descendant_files": list(node.descendant_files)})


def summary_chunks(tree: Tree, texts: dict[str, str], omitted: Sequence[str] = ()) -> list[Any]:
    """The summary nodes of one row in tree order: every node with a text, minus `omitted` (the tree's shared omissions)."""
    skip = set(omitted) | set(tree.omitted)
    return [node_chunk(n, texts[n.node_id]) for n in tree.nodes if n.node_id in texts and n.node_id not in skip]


def collapsed_index(leaves: Sequence[Any], nodes: Sequence[Any], embedder: Any) -> Any:
    """Leaves first, then summary nodes, in one InMemoryHybridIndex (router off, no reranker, retrieve_k 50)."""
    from app.retrieval.hybrid import InMemoryHybridIndex

    return InMemoryHybridIndex(list(leaves) + list(nodes), embedder=embedder, retrieve_k=DEPTH, enable_router=False, enable_rerank=False)


def ranked(index: Any, question: str, qvec: np.ndarray, k: int = DEPTH) -> list[Any]:
    """The row's ranked hits to depth k (the fused list, RRF order, ties in rrf_score_map's insertion order)."""
    return list(index.retrieve(question, k=k, query_vec=qvec).hits)


# ---------------------------------------------------------------- the node table and the node-to-file rule


def node_table(leaves: Sequence[Any], trees: Sequence[Tree]) -> dict[str, Any]:
    """The corpus's node table: leaves (corpus order; each with its file's index in the file table), then every tree's
    summary nodes in tree order (each with its descendant files' indices). Rankings store indices into it."""
    files = list(dict.fromkeys(c.path for c in leaves))
    fidx = {f: i for i, f in enumerate(files)}
    entries: list[dict[str, Any]] = [{"ref": c.chunk_id, "leaf": True, "file": fidx[c.path]} for c in leaves]
    for t in trees:
        for n in t.nodes:
            entries.append({"ref": n.ref, "leaf": False, "files": [fidx[f] for f in n.descendant_files]})
    return {"files": files, "nodes": entries}


def expand(ranking: Sequence[int], table: dict[str, Any], depth: int = DEPTH) -> tuple[list[str], int]:
    """(gold-comparable file list, files placed by path order) from a ranked list of node-table indices: a leaf gives its
    file; a summary node gives its descendant files ordered by their best leaf rank in the same list, then by path; a
    file already listed is skipped; cut at `depth` files."""
    files, nodes = table["files"], table["nodes"]
    best: dict[int, int] = {}
    for pos, i in enumerate(ranking):
        e = nodes[i]
        if e["leaf"] and e["file"] not in best:
            best[e["file"]] = pos
    out: list[int] = []
    seen: set[int] = set()
    by_path = 0
    for i in ranking:
        e = nodes[i]
        if e["leaf"]:
            add = [e["file"]]
            placed = [False]
        else:
            ranked_files = sorted((f for f in e["files"] if f in best), key=lambda f: best[f])
            rest = sorted((f for f in e["files"] if f not in best), key=lambda f: files[f])
            add = ranked_files + rest
            placed = [False] * len(ranked_files) + [True] * len(rest)
        for f, p in zip(add, placed):
            if f in seen:
                continue
            seen.add(f)
            out.append(f)
            by_path += int(p)
            if len(out) >= depth:
                return [files[f] for f in out], by_path
    return [files[f] for f in out], by_path


def ranking_indices(hits: Sequence[Any], ref_index: dict[str, int]) -> list[int]:
    return [ref_index[h.chunk.chunk_id] for h in hits]


def ranking_sha256(rankings: Sequence[Sequence[int]]) -> str:
    import hashlib

    return hashlib.sha256(json.dumps([list(r) for r in rankings], separators=(",", ":")).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- H0 (the module's own wiring) and the gate


def h0_level(question: str) -> str:
    from app.graph.hierarchy import route_level

    return route_level(question)


def gate_fires(question: str) -> bool:
    """The aggregation gate of G1 and G2: QueryRouter says aggregation_query (written with fixture v1's questions in view)."""
    from app.retrieval.router import QueryRouter, RouteType

    return QueryRouter().route(question).route == RouteType.AGGREGATION


# ---------------------------------------------------------------- reader contexts


def hit(chunk: Any, rank: int, score: float = 0.0) -> Any:
    from app.retrieval.types import RetrievalHit

    return RetrievalHit(chunk=chunk, score=score, rank=rank)


def reader_prompt(question: str, hits: Sequence[Any]) -> str:
    """build_prompt(question, hits[:8], n=8), byte-identical: every row gets the same n and the same cut."""
    return spec.reader_prompt(question, list(hits)[: spec.READER_N], spec.READER_N)


def sources_chars(hits: Sequence[Any], n: int) -> int:
    from app.agent.generate import sources_block

    return len(sources_block(list(hits)[:n], n=n))


def fill_prompt(question: str, arm_hits: Sequence[Any], p0_hits: Sequence[Any]) -> tuple[str, dict[str, Any]]:
    """P0b(arm): P0's leaves in P0's order, as many as fit the arm's rendered sources block. C = len(sources_block(arm
    hits[:8], n=8)); m = the largest value in 1..50 with len(sources_block(p0_hits[:m], n=m)) <= C. When the arm's prompt
    equals P0's, m = 8 and the prompt is P0's. m = 50 (or P0's whole list) is "budget not reached"; when even m = 1
    exceeds C, m = 1 and the question is counted "budget below one source"."""
    c = sources_chars(arm_hits, spec.READER_N)
    top = min(DEPTH, len(p0_hits))
    m = 0
    for j in range(1, top + 1):
        if sources_chars(p0_hits, j) <= c:
            m = j
        else:
            break
    below = m == 0
    m = max(m, 1)
    prompt = spec.reader_prompt(question, list(p0_hits)[:m], m)
    return prompt, {"C": c, "m": m, "budget_not_reached": m == top and not below, "budget_below_one_source": below}


def whole_corpus_prompt(question: str, leaves: Sequence[Any]) -> str:
    """W: every leaf in corpus order, n = all (the reference row)."""
    hits = [hit(c, i + 1) for i, c in enumerate(leaves)]
    return spec.reader_prompt(question, hits, len(hits))


# ---------------------------------------------------------------- one corpus: every row's ranking and every reader prompt


@dataclass
class CorpusRows:
    """What one corpus produces before any answer: the trees, the node table, each ranked row's node ranking (indices)
    and hits per question, H0's levels, the gate's decisions, and every reader prompt (row, question) -> prompt."""
    leaves: list[Any]
    trees: dict[str, Tree]
    texts: dict[str, dict[str, str]]  # row id -> {node id: text} of its summary nodes
    table: dict[str, Any]
    rankings: dict[str, dict[str, list[int]]] = field(default_factory=dict)  # row id -> question id -> indices
    hits: dict[str, dict[str, list[Any]]] = field(default_factory=dict)
    h0_levels: dict[str, str] = field(default_factory=dict)
    gate: dict[str, bool] = field(default_factory=dict)
    prompts: dict[tuple[str, str], str] = field(default_factory=dict)
    fill: dict[tuple[str, str], dict[str, Any]] = field(default_factory=dict)
    fired: dict[str, dict[str, Any]] = field(default_factory=dict)


def row_texts(trees: dict[str, Tree], leaves: Sequence[Any], llm_bodies: dict[str, dict[str, str | None]]) -> dict[str, dict[str, str]]:
    """{row id: {node id: text}}: H1/K1 on the path tree (extractive, paths), H3 (path tree, LLM bodies; a failed node
    omitted from H3 only), H2 (cluster tree, LLM), H4 and K2 (extractive and paths on H2's tree object; H2's omitted nodes
    omitted too, by summary_chunks), S1/S2 (their own trees, LLM)."""
    out: dict[str, dict[str, str]] = {}
    pt = trees["path"]
    out["H1"] = extractive_texts(pt, leaves)
    out["K1"] = paths_texts(pt)
    out["H3"] = llm_texts(pt, llm_bodies.get("path", {}))
    if "cluster" in trees:
        ct = trees["cluster"]
        out["H2"] = llm_texts(ct, llm_bodies.get("cluster", {}))
        out["H4"] = extractive_texts(ct, leaves)
        out["K2"] = paths_texts(ct)
    for row, name in (("S1", "cluster-s1"), ("S2", "cluster-s2")):
        if name in trees:
            out[row] = llm_texts(trees[name], llm_bodies.get(name, {}))
    return out


def build_rows(leaves: Sequence[Any], trees: dict[str, Tree], llm_bodies: dict[str, dict[str, str | None]],
               questions: Sequence[tuple[str, str]], embedder: MemoEmbedder, *, reader_questions: dict[str, Sequence[str]],
               rows: Sequence[str]) -> CorpusRows:
    """Rank every question for every ranked row in `rows` and assemble every reader prompt. `questions`: (id, text) in
    gold order; `reader_questions`: row id -> the question ids whose answers it needs. Trees are built before this is
    called (no question reaches a tree)."""
    texts = row_texts(trees, leaves, llm_bodies)
    order = [t for t in spec.TREES if t in trees]
    table = node_table(leaves, [trees[t] for t in order])
    ref_index = {e["ref"]: i for i, e in enumerate(table["nodes"])}
    out = CorpusRows(leaves=list(leaves), trees=trees, texts=texts, table=table)
    qvec = {qid: embedder.query_vector(text) for qid, text in questions}

    indices: dict[str, Any] = {"P0": collapsed_index(leaves, [], embedder)}
    for row in ("H1", "H2", "H3", "H4", "K1", "K2", "S1", "S2"):
        if row in rows and row in texts:
            tree = trees[spec.TREE_OF[row]]
            indices[row] = collapsed_index(leaves, summary_chunks(tree, texts[row]), embedder)
    level_index: dict[str, Any] = {}
    pt = trees["path"]
    for row, index in indices.items():
        out.rankings[row], out.hits[row] = {}, {}
        for qid, text in questions:
            h = ranked(index, text, qvec[qid])
            out.hits[row][qid] = h
            out.rankings[row][qid] = ranking_indices(h, ref_index)
    if "H0" in rows:
        out.rankings["H0"], out.hits["H0"] = {}, {}
        for qid, text in questions:
            level = h0_level(text)
            out.h0_levels[qid] = level
            if level == "chunk":
                h = out.hits["P0"][qid]
            else:
                if level not in level_index:
                    ex = extractive_texts(pt, leaves)
                    level_index[level] = collapsed_index([], [node_chunk(n, ex[n.node_id]) for n in pt.nodes if n.level == level], embedder)
                h = ranked(level_index[level], text, qvec[qid])
            out.hits["H0"][qid] = h
            out.rankings["H0"][qid] = ranking_indices(h, ref_index)
    for gate_row, arm in (("G1", "H1"), ("G2", "H2")):
        if gate_row in rows and arm in out.hits:
            out.rankings[gate_row], out.hits[gate_row] = {}, {}
            for qid, text in questions:
                fires = gate_fires(text)
                out.gate[qid] = fires
                src = arm if fires else "P0"
                out.hits[gate_row][qid] = out.hits[src][qid]
                out.rankings[gate_row][qid] = out.rankings[src][qid]
    texts_by_id = dict(questions)
    for row, qids in reader_questions.items():
        if row not in rows:
            continue
        for qid in qids:
            q = texts_by_id[qid]
            if row == "W":
                out.prompts[(row, qid)] = whole_corpus_prompt(q, leaves)
            elif row.startswith("P0b("):
                arm = row[4:-1]
                if arm not in out.hits:
                    continue
                prompt, info = fill_prompt(q, out.hits[arm][qid], out.hits["P0"][qid])
                out.prompts[(row, qid)] = prompt
                out.fill[(row, qid)] = info
            elif row in out.hits:
                out.prompts[(row, qid)] = reader_prompt(q, out.hits[row][qid])
    out.fired = fired_counts(out, [qid for qid, _ in questions])
    return out


def fired_counts(rows: CorpusRows, qids: Sequence[str]) -> dict[str, dict[str, Any]]:
    """Per ranked row: questions with a summary node in the top 10 and in the reader's top 8, and reader prompts that differ
    from P0's (where both exist)."""
    out = {}
    nodes = rows.table["nodes"]
    for row, by_q in rows.rankings.items():
        top10 = sum(1 for q in qids if q in by_q and any(not nodes[i]["leaf"] for i in by_q[q][:10]))
        top8 = sum(1 for q in qids if q in by_q and any(not nodes[i]["leaf"] for i in by_q[q][: spec.READER_N]))
        differ = sum(1 for q in qids if (row, q) in rows.prompts and ("P0", q) in rows.prompts and rows.prompts[(row, q)] != rows.prompts[("P0", q)])
        out[row] = {"summary_in_top10": top10, "summary_in_top8": top8, "prompts_differing_from_p0": differ, "n": len(qids)}
    return out


def summarizer_for(call: Callable[[str], str | None]) -> Callable[[list[str]], str | None]:
    """The cluster tree's `summarize`: the member bodies -> RAPTOR's prompt -> the caller's cached call (which returns the
    cleaned body, or None for a failed, empty or overflowed call)."""
    def summarize(member_bodies: list[str]) -> str | None:
        return call(spec.summary_prompt(member_bodies))
    return summarize
