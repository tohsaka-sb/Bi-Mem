"""Render completed local memory diagnostic runs without loading model dependencies."""
import argparse
import json
from pathlib import Path


def render(root):
    lines = ['# Bi-Mem 真实模型小规模评测结果', '',
             '各组实际模型、向量模型、样本范围和源码指纹详见对应 manifest。', '',
             '| 数据集 / 样本 | 输入 | 检查数 | Bi-Mem | 无记忆对照 | 恢复校验 |',
             '| --- | ---: | ---: | ---: | ---: | --- |']
    details = []
    for directory in sorted(Path(root).iterdir()):
        manifest_path, summary_path = directory / 'manifest.json', directory / 'summary.json'
        if not manifest_path.exists() or not summary_path.exists():
            continue
        manifest = json.loads(manifest_path.read_text())
        summary = json.loads(summary_path.read_text())
        if summary['status'] != 'completed':
            details += ['', f"## 失败记录：{directory.name}", '', f"- failed ({summary.get('error_type', 'unknown')}); 不报告质量分数。"]
            continue
        baseline = f"{summary['no_memory_score']:.1%}" if 'no_memory_score' in summary else '—'
        lines.append(f"| {manifest['benchmark']} / {manifest['case_id']} | {summary['input_count']} | "
                     f"{summary['evaluated_checks']} | {summary['score']:.1%} | {baseline} | "
                     f"{'通过' if summary['restore_verified'] else '失败'} |")
        details += ['', f"## {directory.name}", '',
                    f"- 模型：`{manifest['model']}`；向量模型：`{manifest['embedding_model']}`。",
                    f"- 指标：`{summary['metric']}`；范围：`{manifest['metadata']['scope']}`。",
                    f"- 图节点：{summary['node_counts']}；未匹配事实：{summary['unmatched_count']}。",
                    f"- 实际操作：{summary['operations']}。",
                    f"- API 调用 {summary['api_calls']} 次，接口/传输失败 {summary['model_failures']} 次。",
                    f"- 输入 token：{summary['usage']['prompt_tokens']:,}；输出 token：{summary['usage']['completion_tokens']:,}。",
                    f"- 摄入 {summary['ingestion_seconds']:.1f} 秒；总计 {summary['elapsed_seconds']:.1f} 秒。",
                    '- 已验证：重新实例化并恢复、恢复后继续写入、问答阶段不修改记忆图。',
                    *( ['- 本结果从失败摄入的 checkpoint 恢复，token 和耗时包含此前失败阶段；原始失败记录保留。']
                       if summary.get('recovered_from_failed_ingestion') else [] ),
                    f"- 原始结果：`{directory / 'results.json'}`；汇总：`{summary_path}`。"]
        audit_path = directory / 'source_audit.json'
        if audit_path.exists():
            audit = json.loads(audit_path.read_text())
            audit_summary = json.loads((directory / 'source_audit_summary.json').read_text())
            details += [f"- 原始来源会话支持性审计：{sum(r['source_session_supported'] for r in audit)}/{len(audit)}；检索证据通过 {sum(r['retrieved_score'] for r in audit)}/{len(audit)}。",
                        f"- 此审计额外调用 {audit_summary['additional_api_calls']} 次，不修改上述 benchmark 分数。"]
    lines += ['', '这里的 AMA 是单条完整轨迹的二元问答准确率；PerMem 是单个用户前缀最终快照的有效事实保留率。',
              '两者分数不能横向比较，也不是作者排行榜成绩。PerMem 有效期筛选会使实际检查数少于配置上限。',
              '生成和裁判同模型；样本很小，不提供总体性能或显著性结论。金额未估算，因为兼容服务的单价未知。']
    return '\n'.join(lines + details) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    Path(args.output).write_text(render(args.root), encoding='utf-8')


if __name__ == '__main__':
    main()
