"""
Optional KG visualizer — renders an adjacency list to a self-contained, Neo4j-style
HTML graph using vis.js (bundled with pyvis).

    pip install pyvis

    from oie_pipeline.visualize import save_kg_html
    save_kg_html(adj_list, story_id="story_001", output_dir="graphs")
"""

import importlib.util
import json
import os
import pathlib
from collections import defaultdict


def _load_vis():
    spec = importlib.util.find_spec("pyvis")
    if spec is None:
        raise ImportError("pyvis not installed — run: pip install pyvis")
    lib_dir = pathlib.Path(spec.origin).parent / "templates" / "lib"
    vis_dir = sorted(lib_dir.glob("vis-*"))[-1]   # pick newest version
    js = (vis_dir / "vis-network.min.js").read_text(encoding="utf-8")
    css = (vis_dir / "vis-network.css").read_text(encoding="utf-8")
    return js, css


_vis_js_cache = _vis_css_cache = None


def _get_vis():
    global _vis_js_cache, _vis_css_cache
    if _vis_js_cache is None:
        _vis_js_cache, _vis_css_cache = _load_vis()
    return _vis_js_cache, _vis_css_cache


# NOTE: no Python {} format strings in this template — all placeholders are __UPPER__
_VIS_TEMPLATE = """\
<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8"/>
  <title>KG: __STORY_ID__</title>
  <style>__VIS_CSS__</style>
  <script>__VIS_JS__</script>
  <style>
    body   { margin:0; background:#1a1a2e; font-family:sans-serif; }
    #graph { width:100vw; height:100vh; }
    #info  {
      position:fixed; bottom:16px; left:16px;
      background:rgba(0,0,0,.75); color:#eef2ff;
      padding:9px 16px; border-radius:8px;
      font-size:13px; max-width:420px; line-height:1.5;
      display:none; pointer-events:none; white-space:pre-wrap;
    }
    #controls { position:fixed; top:12px; right:12px; z-index:10; }
    button {
      background:#e07b54; color:#fff; border:none;
      padding:6px 16px; border-radius:6px;
      cursor:pointer; font-size:13px;
    }
    button:hover { background:#c8613c; }
  </style>
</head>
<body>
<div id="graph"></div>
<div id="info"></div>
<div id="controls">
  <button id="btn" onclick="togglePhysics()">&#9646;&#9646; Freeze</button>
</div>
<script>
var nodes = new vis.DataSet(__NODES_JSON__);
var edges = new vis.DataSet(__EDGES_JSON__);

var net = new vis.Network(
  document.getElementById("graph"),
  { nodes: nodes, edges: edges },
  {
    nodes: {
      shape: "dot",
      size: 22,
      font:  { size:13, color:"#ffffff", strokeWidth:0, face:"sans-serif" },
      color: {
        background: "#e07b54", border: "#b85a35",
        highlight:  { background:"#f0a080", border:"#e07b54" },
        hover:      { background:"#f09070", border:"#e07b54" }
      },
      borderWidth: 2
    },
    edges: {
      width: 1.4,
      selectionWidth: 2.5,
      font: {
        size: 9, color: "#c8d8e8",
        strokeWidth: 0, align: "middle",
        background: "rgba(26,26,46,0.88)"
      },
      color: { color:"#5a7a9a", highlight:"#88aabb", hover:"#88aabb" },
      arrows: { to: { enabled:true, scaleFactor:0.65 } }
    },
    physics: {
      stabilization: { iterations:300, fit:true },
      barnesHut: {
        gravitationalConstant: -6000,
        springLength: 200,
        springConstant: 0.03,
        damping: 0.15
      }
    },
    interaction: { hover:true, tooltipDelay:100, hideEdgesOnDrag:true }
  }
);

var infoBox = document.getElementById("info");

net.on("hoverEdge", function(p) {
  var e = edges.get(p.edge);
  infoBox.style.display = "block";
  infoBox.textContent = (e.fromLabel || e.from) + "  →[" + e.title + "]→  " + (e.toLabel || e.to);
});
net.on("blurEdge",  function() { infoBox.style.display = "none"; });

net.on("hoverNode", function(p) {
  var n = nodes.get(p.node);
  infoBox.style.display = "block";
  infoBox.textContent = n.title || n.label;
});
net.on("blurNode",  function() { infoBox.style.display = "none"; });

var frozen = false;
function togglePhysics() {
  frozen = !frozen;
  net.setOptions({ physics: { enabled: !frozen } });
  document.getElementById("btn").innerHTML = frozen ? "&#9654; Unfreeze" : "&#9646;&#9646; Freeze";
}
</script>
</body>
</html>"""


MAX_NODE_LABEL = 14
MAX_EDGE_LABEL = 10


def save_kg_html(adj_list: dict, story_id, output_dir: str = "kg_graphs"):
    os.makedirs(output_dir, exist_ok=True)
    vis_js, vis_css = _get_vis()

    def trunc_node(s): return s if len(s) <= MAX_NODE_LABEL else s[:MAX_NODE_LABEL - 2] + ".."
    def trunc_rel(s):  return s if len(s) <= MAX_EDGE_LABEL else s[:MAX_EDGE_LABEL - 2] + ".."

    degree = defaultdict(int)
    for src, adj_edges in adj_list.items():
        for tgt, _ in adj_edges:
            degree[src] += 1
            degree[tgt] += 1

    nodes_data = [
        {"id": n, "label": trunc_node(n), "title": n,
         "size": 18 + min(degree[n] * 1.5, 22)}
        for n in set(degree)
    ]

    edge_count = defaultdict(int)
    edges_data = []
    for src, adj_edges in adj_list.items():
        for tgt, relation in adj_edges:
            key = (src, tgt)
            n = edge_count[key]
            edge_count[key] += 1
            roundness = round(min(0.2 * (n + 1), 0.8), 2)
            edges_data.append({
                "from": src, "to": tgt,
                "fromLabel": trunc_node(src),
                "toLabel": trunc_node(tgt),
                "title": relation,            # shown in info box on hover
                "label": trunc_rel(relation), # short label always on graph
                "smooth": {"type": "curvedCW", "roundness": roundness},
            })

    html = (_VIS_TEMPLATE
            .replace("__STORY_ID__", str(story_id))
            .replace("__VIS_CSS__", vis_css)
            .replace("__VIS_JS__", vis_js)
            .replace("__NODES_JSON__", json.dumps(nodes_data))
            .replace("__EDGES_JSON__", json.dumps(edges_data)))

    out_path = os.path.join(output_dir, f"{story_id}.html")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"    📊 Graph saved → {out_path}")
    return out_path
