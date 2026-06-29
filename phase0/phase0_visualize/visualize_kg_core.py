import os
import json

CUR_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(CUR_DIR)

KG_PATH = os.path.join(BASE_DIR, "phase0_kg_with_chunks.json")
OUT_HTML = os.path.join(CUR_DIR, "kg_core_visualization ver.html")

CORE_TYPES = {"Character", "Event", "Organization", "WorldRule", "World"}

def main():
    with open(KG_PATH, "r", encoding="utf-8") as f:
        kg = json.load(f)

    nodes = kg.get("nodes", [])
    edges = kg.get("edges", [])

    allowed = {}
    for n in nodes:
        if n.get("type") in CORE_TYPES:
            nid = n["id"]
            allowed[nid] = {
                "id": nid,
                "label": n.get("name", nid),
                "title": f"{n.get('type','Unknown')} : {nid}",
                "group": n.get("type", "Unknown"),
            }

    vis_edges = []
    for e in edges:
        s = e.get("source")
        t = e.get("target")
        if s in allowed and t in allowed:
            vis_edges.append({
                "from": s,
                "to": t,
                "label": e.get("relation", ""),
                "arrows": "to",
                "font": {"align": "middle"},
            })

    vis_nodes = list(allowed.values())

    html = f"""<!doctype html>
<html lang="ja">
<head>
  <meta charset="utf-8"/>
  <title>KG Core Visualization</title>
  <script src="https://unpkg.com/vis-network/standalone/umd/vis-network.min.js"></script>
  <style>
    body {{ margin: 0; font-family: Arial, sans-serif; }}
    #mynetwork {{ width: 100vw; height: 100vh; border: 1px solid #ddd; }}
    .panel {{
      position: fixed; top: 10px; left: 10px; z-index: 10;
      background: rgba(255,255,255,0.92); padding: 10px 12px;
      border: 1px solid #ddd; border-radius: 8px;
      font-size: 13px;
    }}
    .panel b {{ display:block; margin-bottom: 6px; }}
  </style>
</head>
<body>
  <div class="panel">
    <b>KG Core</b>
    nodes: {len(vis_nodes)}<br/>
    edges: {len(vis_edges)}<br/>
    操作: ドラッグ / ホイール拡大縮小
  </div>
  <div id="mynetwork"></div>

  <script>
    const nodes = new vis.DataSet({json.dumps(vis_nodes, ensure_ascii=False)});
    const edges = new vis.DataSet({json.dumps(vis_edges, ensure_ascii=False)});

    const container = document.getElementById("mynetwork");
    const data = {{ nodes, edges }};

    const options = {{
      interaction: {{
        hover: true,
        tooltipDelay: 50,
      }},
      physics: {{
        enabled: true,
        stabilization: {{ iterations: 200 }},
      }},
      nodes: {{
        shape: "dot",
        size: 14,
        font: {{ size: 16 }},
      }},
      edges: {{
        smooth: true,
        font: {{ size: 12 }},
      }},
      groups: {{
        Character: {{}},
        Event: {{}},
        Organization: {{}},
        WorldRule: {{}},
        World: {{}}
      }}
    }};

    const network = new vis.Network(container, data, options);
  </script>
</body>
</html>
"""

    with open(OUT_HTML, "w", encoding="utf-8") as f:
        f.write(html)

    print("Saved:", OUT_HTML)

if __name__ == "__main__":
    main()
