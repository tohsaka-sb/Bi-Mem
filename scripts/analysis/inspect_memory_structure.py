"""Local structural ablations; no API calls and no modification of frozen graphs."""
import argparse
import json
from pathlib import Path

import networkx as nx
import numpy as np

from scripts.eval.benchmark_recent import write_json
from src.bimem.core.memory_layer import AgenticMemorySystem


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--old-root', default='output/benchmarks/2026-10-25')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    output = {}
    for name in ['ama_episode0', 'permem_user0_prefix12_fixed']:
        memory = AgenticMemorySystem(model_name='/tmp/bimem-benchmark-model', storage_path=Path(args.old_root) / name / 'memory.pkl')
        ids = memory.fact_node_ids[:100]  # Exactly the population at the first clustering event.
        texts = [memory.graph.nodes[n]['content'] for n in ids]
        matrix = memory.retriever.model.encode(texts, normalize_embeddings=True)
        similarities = matrix @ matrix.T
        mask = ~np.eye(len(ids), dtype=bool)
        records = []
        variants = [('threshold', t) for t in [.2, .35, .5, .65, .8, .9, .95]] + [('knn', k) for k in [3, 5, 10]]
        for mode, value in variants:
            graph = nx.Graph()
            graph.add_nodes_from(range(len(ids)))
            if mode == 'threshold':
                for i in range(len(ids)):
                    for j in range(i + 1, len(ids)):
                        if similarities[i, j] > value:
                            graph.add_edge(i, j)
            else:
                for i in range(len(ids)):
                    neighbors = np.argsort(similarities[i])[::-1]
                    for j in [int(j) for j in neighbors if j != i][:value]:
                        graph.add_edge(i, j)
            communities = list(nx.algorithms.community.label_propagation_communities(graph))
            records.append({'mode': mode, 'value': value, 'density': nx.density(graph),
                            'communities': len(communities), 'largest_community': max(map(len, communities))})
        output[name] = {'fact_count_at_first_cluster': len(ids),
                        'cosine_quantiles': {str(q): float(np.quantile(similarities[mask], q)) for q in [0, .25, .5, .75, 1]},
                        'structural_sweep': records,
                        'note': 'No summaries or QA rerun; these are structural diagnostics, not quality gains.'}
    write_json(args.output, output)
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    main()
