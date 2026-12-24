"""Render the V2 pilot report from saved predictions and API accounting."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', default='output/benchmarks/2026-10-28-longmemeval-v2-run4')
    parser.add_argument('--output', default='docs/benchmarks/2026-10-27-longmemeval-v2.md')
    args = parser.parse_args()
    root = Path(args.root)
    manifest = json.loads((root / 'manifest.json').read_text())
    summary = json.loads((root / 'summary.json').read_text()) if (root / 'summary.json').exists() else None
    interruption = json.loads((root / 'interruption.json').read_text()) if (root / 'interruption.json').exists() else None
    resumption_path = root / 'resumption_2026-10-28.json'
    resumption = json.loads(resumption_path.read_text()) if resumption_path.exists() else None
    deferred_path = root / 'deferred_status.json'
    deferred = json.loads(deferred_path.read_text()) if deferred_path.exists() else None
    if interruption and resumption and resumption.get('resumed_at_utc', '') > interruption.get('time_utc', ''):
        interruption = None  # Preserve the earlier interruption as history.
    budget_block = bool(interruption and ('exceededbudget' in interruption['provider_response'].get('message', '').lower()
                                         or interruption.get('status') == 'blocked_api_budget'))
    predictions = json.loads((root / 'predictions.json').read_text()) if (root / 'predictions.json').exists() else []
    calls = [json.loads(x) for x in (root / 'api_calls.jsonl').read_text().splitlines()] if (root / 'api_calls.jsonl').exists() else []
    prefetch_log = root / 'enterprise_prefetch/api_calls.jsonl'
    prefetch_calls = [json.loads(x) for x in prefetch_log.read_text().splitlines()] if prefetch_log.exists() else []
    chunk_logs = sorted(root.glob('chunk_prefetch*/api_calls.jsonl'))
    chunk_calls = [json.loads(x) for log in chunk_logs for x in log.read_text().splitlines()]
    all_calls = calls + prefetch_calls + chunk_calls
    notes = [json.loads(p.read_text()) for p in (root / 'trajectory_notes').glob('*.json') if '.part' not in p.name]
    lines = ['# LongMemEval-V2：Bi-Mem 文本模式 Small 版测试', '',
             '日期：2026-10-27。接口：USTC，模型 `deepseek-v4-flash-ascend`，temperature=0，thinking 关闭。', '',
             '## 测试范围', '',
             '数据来自作者的 [LongMemEval-V2 数据集](https://huggingface.co/datasets/xiaowu0162/longmemeval-v2)，评测规则来自[官方代码](https://github.com/xiaowu0162/LongMemEval-V2)。',
             f"数据版本 `{manifest['dataset_revision']}`；代码版本 `{manifest['official_code_revision']}`。questions、haystack 和 1,195,604,539 字节的 trajectories 文件均对照官方 checksums.sha256 校验。", '',
             '- 按发布顺序，在 web / enterprise 两领域各选 6 类文本题，每类 2 题，共 24 题。类别用于分层选题和汇总，不传给检索与作答。没有按参考答案或结果筛题。前提错误题占 12/24，是按类型平衡抽样，并不代表官方全量问题的比例。',
             '- 每领域使用官方 Small 映射的全部 100 条轨迹，独立建立记忆库；没有缩短为前若干条历史，也没有把两个领域的历史混在一起。',
             '- 每条轨迹保留 goal、outcome、每个状态的 URL、动作、thought 与 accessibility tree 变化。连续树用 unified diff 编码；原始状态顺序保留。截图未输入文本模型，因此含图片的 gotchas 题不在本轮范围内。',
             '- 为适配原框架的文本事实输入，完整文本先按 120,000 字符连续分块，由 DeepSeek 生成部分笔记，再合并为每轨迹一条笔记；每条笔记请求不超过 2,000 字符。分块不遗漏字符，LLM 笔记压缩会损失信息。',
             '- 一条轨迹笔记对应一个事实节点；关键词、标签和 context 采用同次笔记生成返回的结构化字段，避免对摘要重复调用一次元数据模型。事实创建后的匹配、聚类、persona 和持久化仍走当前核心路径。',
             '- 每库 100 条事实，未匹配池阈值 100、事实上限 1000，沿用默认规则。本轮不验证超过 1000 后的旧节点压缩。时间戳仅编码摄入顺序，不冒充来源事件时间。',
             '- 检索使用 graph_traversal、k=10；回答上下文上限 24,000 个 cl100k_base token，逐题记录截断前后长度。该 token 计数是代理口径，非 DeepSeek 原生 tokenizer。',
             '- Bi-Mem 与无记忆使用相同官方领域 system prompt 和问题文本。前者只额外收到检索内容。参考答案只交给评分器。',
             '- 普通题直接使用官方 eval_function 与 boxed 答案提取；前提错误题使用官方判分提示，裁判更换为同一 DeepSeek。UNKNOWN 不自动算前提识别正确。', '',
             '**这是一项使用轨迹笔记适配器的小规模文本诊断，不是原始截图输入测试、451 题全量成绩或官方固定模型排行榜结果。** 官方固定 reader、judge、embedding、上下文预算与本轮配置不同，不计算 LAFS 或可比的延迟排名。', '',
             '## 结果', '']
    if resumption:
        lines[4:4] = ['2026-10-28 继续执行。最小探针返回 HTTP 200，响应模型为 `deepseek-v4-flash-ascend`；本轮笔记、回答和 LLM 裁判均使用该 DeepSeek 接口，未切换为 GPT-4o。', '']
    if deferred and not summary:
        names = {'waiting': '等待额度恢复', 'probing': '检查接口', 'evaluating': '执行剩余评测',
                 'postprocessing': '核对结果并生成报告', 'blocked_api': '接口仍不可用',
                 'failed': '自动执行出现错误', 'failed_evaluation': '评测尚未完成', 'cancelled': '已取消'}
        lines[4:4] = [f"后台续跑状态：**{names.get(deferred['state'], deferred['state'])}**。计划最早执行时间 `{deferred['not_before']}`（北京时间）；完成后自动更新本报告。`deferred_status.json` 记录实际进度。", '']
    if interruption and not summary:
        reason = 'API 预算已耗尽' if budget_block else 'API 暂不可用'
        lines[4:4] = [f'**状态：{reason}，已停止请求。完成 {len(notes)}/200 条轨迹笔记、{len(predictions)}/48 个条件预测；整体评测未完成。**', '']
    if interruption and not summary:
        accounting = '这是上游所报 Key 的累计支出，不是本轮可独立对账的精确费用；接口单价未知。' if budget_block else '接口失败不计作答案错误。'
        lines += ['**整体评测尚未完成，未完成的条目没有准确率。**', '',
                  f"独立最小探针返回 HTTP {interruption['provider_response']['status_code']}：`" + interruption['provider_response']['message'] + '`。' + accounting, '',
                  f"已保留 {len(notes)}/200 条完整轨迹笔记及已完成分块，已完成 {len(predictions)}/48 个条件预测。未完成的条目不记为 0 分，不把部分结果当作全量评测通过。", '',
                  '得知额度错误后已终止主运行，避免继续重试；未完成请求的 usage 可能未返回，所以日志 token 汇总也不是完整账单。额度恢复或换用可用接口后可以续跑。', '']
    if summary:
        lines += ['| 条件 | 正确数 | 准确率 | UNKNOWN 数 |', '| --- | ---: | ---: | ---: |']
        for name, row in summary['conditions'].items():
            lines.append(f"| {name} | {row['correct']}/{row['n']} | {row['accuracy']:.1%} | {row['unknown']} |")
        lines += ['', '| 领域 / 类型 | Bi-Mem | 无记忆 |', '| --- | ---: | ---: |']
        for field in ('by_domain', 'by_type'):
            for name, row in summary['conditions']['bimem'][field].items():
                other = summary['conditions']['no_memory'][field][name]
                lines.append(f"| {name} | {row['correct']}/{row['n']} | {other['correct']}/{other['n']} |")
        lines += ['', f"保存后重新加载的一致性检查：`{summary['restore_checks']}`。检索和作答阶段未改动记忆图。",
                  '这些问题来自每领域同一个历史库，样本相关且数量少；总分差不能直接推广为全数据集效果。']
    elif not interruption:
        lines += [f'运行中：已生成 {len(notes)}/200 条轨迹笔记，已完成 {len(predictions)}/48 个条件预测。未完成前不报告准确率。']
    if predictions and not summary:
        lines += ['', '以下仅汇总已完成预测，仍非完整 24 题结果。', '',
                  '| 领域 | 条件 | 已完成预测正确数 |', '| --- | --- | ---: |']
        for domain in sorted({p['domain'] for p in predictions}):
            for condition in ('bimem', 'no_memory'):
                subset = [p for p in predictions if p['domain'] == domain and p['condition'] == condition]
                if subset:
                    lines.append(f"| {domain} | {condition} | {sum(p['correct'] for p in subset)}/{len(subset)} |")
    if manifest.get('output_token_budgets'):
        lines += ['', '输出预算：`' + json.dumps(manifest['output_token_budgets']) + '`。前期 1,600 token 笔记出现过 length 截断，完整 JSON 未生成的调用只记录为预处理失败；提高输出上限后补齐。已成功、正常 stop 的缓存笔记继续复用，提示、温度和所需正文长度不变。']
    if predictions:
        lines += ['', '## 逐题结果', '', '| 领域 | 题目 ID | 类型 | Bi-Mem | 无记忆 |', '| --- | --- | --- | --- | --- |']
        groups = {}
        for row in predictions:
            groups.setdefault(row['question_id'], {})[row['condition']] = row
        for qid, pair in groups.items():
            first = next(iter(pair.values()))
            labels = ['正确' if pair[c]['correct'] else '错误' for c in ('bimem', 'no_memory') if c in pair]
            lines.append(f"| {first['domain']} | {qid} | {first['question_type']} | " + ' | '.join(labels) + ' |')
    if notes:
        lines += ['', '## 轨迹笔记压缩规模', '',
                  f"已处理完整轨迹 {len(notes)} 条、源状态 {sum(n['source_states'] for n in notes)} 个；差分文本共 {sum(n['source_text_chars'] for n in notes):,} 字符，连续分块共 {sum(n['chunk_count'] for n in notes)} 段。最终事实笔记正文共 {sum(len(n['note']['content']) for n in notes):,} 字符。这个差距说明笔记适配层有明显的信息压缩，不能将所有缺失都归因于核心记忆图。"]
    audit_path = root / 'phrase_presence_audit.json'
    if audit_path.exists():
        audit = json.loads(audit_path.read_text())
        lines += ['', '## 参考短语出现性检查', '',
                  f"对 {audit['n']} 道短语匹配题，参考短语全部出现的题数：来源文本 {audit['counts']['source']}，分块笔记 {audit['counts'].get('part', '未统计')}，结构化轨迹笔记 {audit['counts']['note']}，检索上下文 {audit['counts']['context']}。",
                  '这只检查规范化后的文本出现性，允许各短语分散在不同轨迹，不能证明语义支持、顺序正确或答案适用于题目；不据此把失败机械归因于某一层。详情见 `phrase_presence_audit.json`。前提错误题及选择题不使用这一检查。']
    integrity_path = root / 'memory_integrity.json'
    if integrity_path.exists():
        integrity = json.loads(integrity_path.read_text())
        lines += ['', '## 记忆完整性与结构', '',
                  '| 领域 | 摄入轨迹 | 事实 | 场景 | 原样保存的笔记正文 | 事实边密度 |',
                  '| --- | ---: | ---: | ---: | ---: | ---: |']
        for domain, row in integrity.items():
            density = f"{row['fact_edge_density']:.1%}" if 'fact_edge_density' in row else '未统计'
            lines.append(f"| {domain} | {row['turn_count']} | {row['levels'].get('fact', 0)} | {row['levels'].get('scene', 0)} | {row['exact_note_content_preserved']} | {density} |")
        lines += ['', '这里的完整性指轨迹笔记写入后的正文，不是原始 accessibility tree 的无损保留。每库事实数仅为 100，未触发 1000 上限压缩；不能用本轮分数评价容量遗忘策略。图密度只是结构观察，本轮没有改稀疏图后重跑 QA。']
    embedding_path = root / 'embedding_input_audit.json'
    if embedding_path.exists():
        embedding = json.loads(embedding_path.read_text())
        lines += ['', '## 向量输入长度检查', '']
        for domain in ('web', 'enterprise'):
            if domain not in embedding:
                continue
            row = embedding[domain]
            lines.append(f"- {domain}：{row['over_limit']}/{row['documents']} 个索引文档超过 {embedding['embedding_input_limit']} token，最长 {row['max_tokens']} token。截断仅影响 dense 编码，全文仍保存在图和 BM25 文档中。")
        target = embedding.get('web', {}).get('q05_target_phrase')
        if target:
            lines += ['', f"具体漏检短语 Login as Customer 位于 token {min(target['phrase_token_indices'])}–{max(target['phrase_token_indices'])}，处于编码范围内；不能用向量截断解释这次漏检。"]
    case_path = root / 'case_diagnosis_web.json'
    if case_path.exists():
        case = json.loads(case_path.read_text())
        hits = case['stored_content_matches']
        lines += ['', '## 已复核的网页失败案例', '',
                  f"题目 `{case['question_id']}` 的参考按钮名 Login as Customer 出现在事实正文中，但对应节点未进入原回答的检索结果，模型回答 UNKNOWN。"]
        for hit in hits:
            if 'offline_hybrid_rank' in hit:
                lines.append(f"离线使用真实 MiniLM/BM25 和相同索引序列化复算，轨迹 `{hit['trajectory_id']}` 排第 {hit['offline_hybrid_rank']}；本轮 k=10。没有据此改参数或重新打分，也不能推断增加 k 后必然答对。")
        lines += ['', '另一题 `06a5a25f` 的精确 UI 提示语 message is added to queue 在原始来源中出现，但在当前分块笔记和最终笔记中均未检出。该检查说明精确字面信息的保留存在缺口，不排除笔记使用了近义表达；并非语义不支持的严格证明。']
    lines += ['', '## 资源与可复核证据', '',
              f"- 已记录 API 调用：{len(all_calls)}（主运行含恢复 {len(calls)}，独立企业笔记预处理 {len(prefetch_calls)}，长轨迹分块预处理 {len(chunk_calls)}）。失败记录：{sum('error_type' in c for c in all_calls)}；失败不算错题。",
              '- token usage：' + '，'.join(f"{k}={sum((c.get('usage') or {}).get(k, 0) for c in all_calls)}" for k in ('prompt_tokens', 'completion_tokens', 'total_tokens')) + '。',
              '- 校园接口共享限速为每 3.4 秒至少间隔一次请求；耗时包含 API 排队和限流，不是本地检索算法的可比延迟。接口单价未知，不估算费用。',
              '- `manifest.json`：题目列表、数据/代码版本、配置和源文件散列。',
              '- `trajectory_notes/`：每段文本散列、部分笔记、合并笔记、来源状态数和分块数。',
              '- `web/memory.pkl`、`enterprise/memory.pkl`：核心增量保存的记忆图，turn_count 记录实际摄入进度；笔记尚未处理完的领域还没有对应文件。',
              '- `predictions.json`：进入问答后记录答案、上下文、节点 ID、官方评测规格、裁判理由与逐题结果。',
              '- `api_calls.jsonl`：usage、完成状态和耗时；密钥不写入日志。',
              '- `source_snapshot/`、`official_snapshot/`、`environment.json`：实际运行代码与环境。', '',
              '- `budget_info.json`：服务端返回的额度重置时间；`deferred_plan.json`、`deferred_status.json`：自动续跑计划与实际状态。', '',
              f'本轮结果目录：`{root}`。49 项离线测试通过，其中新增适配器测试覆盖分层选题、状态变化保留、连续分块、缺失历史拒绝、超时/限流恢复计数、预算耗尽停止重试、截断后的 JSON 输出预算恢复，以及延迟续跑保留配置和代码变更时停止执行。', '',
              '## 复现', '',
              '先运行 `python -m scripts.maintenance.download_longmemeval_v2` 获取并校验文本数据；将官方仓库检出为上述代码版本，并准备 MiniLM 本地模型（与上一轮相同的固定版本）。',
              '设置公开端点 `BIMEM_EVAL_API_BASE=https://api.llm.ustc.edu.cn/v1`、`OPENAI_API_BASE=https://api.llm.ustc.edu.cn/v1`，运行：', '',
              '```bash',
              'python -m scripts.eval.benchmark_longmemeval_v2 \\',
              '  --official-code data/benchmarks/longmemeval-v2/official_code \\',
              '  --embedding-model data/benchmarks/models/MiniLM \\',
              '  --workers 8 \\',
              '  --output output/benchmarks/longmemeval-v2-reproduction \\',
              '  --key-stdin',
              '```', '',
              '终端会隐藏凭证输入。中断后使用相同配置追加 `--resume`，复用已完成的轨迹笔记和事实节点。',
              '生成报告：`python -m scripts.analysis.report_longmemeval_v2`。']
    if interruption and not summary:
        lines += ['', '## 额度恢复后的续跑命令', '',
                  '先确认接口额度已恢复，再在相同代码、模型和参数下执行；凭证通过隐藏终端输入。', '',
                  '```bash',
                  'BIMEM_EVAL_API_BASE=https://api.llm.ustc.edu.cn/v1 \\',
                  'OPENAI_API_BASE=https://api.llm.ustc.edu.cn/v1 \\',
                  'CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \\',
                  'TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1 \\',
                  '/home/tsdhyan/miniconda3/envs/amem_env/bin/python -u \\',
                  '  -m scripts.eval.benchmark_longmemeval_v2 \\',
                  '  --output output/benchmarks/2026-10-27-longmemeval-v2-run3 \\',
                  '  --reuse-notes-from output/benchmarks/2026-10-27-longmemeval-v2-run2 \\',
                  '  --official-code data/benchmarks/longmemeval-v2/official_code \\',
                  '  --workers 12 --resume --key-stdin',
                  '```', '',
                  '该命令会复用现有完整笔记和分块，并重新校验来源散列；不是从头重复所有请求。恢复后若运行完成，最终 summary.json 优先于旧 interruption.json。']
    if prefetch_calls:
        lines += ['', '`enterprise_prefetch/` 独立预处理企业历史中最后 50 条轨迹，使用相同来源、模型、提示与分块配置；完整笔记原子发布到主缓存，主运行再次核对来源散列，并始终按官方顺序摄入事实。预处理只影响执行调度，不使用问题或参考答案。其调用编号属于独立日志；上述总数已合并两份日志，`summary.json` 中主进程 API 计数本身不包含这份独立日志。']
        if (root / 'enterprise_prefetch/failure.json').exists():
            lines += ['', '企业独立预处理曾因请求超时结束；该阶段没有质量分数。成功笔记和分块已保留，缺失项由最终主运行补齐；不能把这个辅助阶段的失败误报为最终评测完成或答案错误。']
    if chunk_calls:
        lines += ['', '`chunk_prefetch*/` 并行处理网页及企业长轨迹的尾部分块，使用与主运行完全相同的来源分块、提示、模型和输出预算，以原子创建方式发布缓存，不替换主运行已经完成的分块。主运行仍按来源顺序合并笔记。调用另记日志并计入上述总数；少量同时进行的重复请求若发生，也保留在账目中，不重复摄入事实。']
    probes = [json.loads(p.read_text()) for p in root.glob('api_probe*.json')]
    if probes:
        lines += ['', f"另有 {len(probes)} 次连通性/额度探针，已返回 usage 合计 {sum((p.get('usage') or {}).get('total_tokens', 0) for p in probes)} token，未混入上述预处理和问答调用记录。"]
    if manifest.get('recovery_parent'):
        recovery = json.loads((root / 'recovery.json').read_text())
        if recovery.get('copied_predictions'):
            lines += ['', f"恢复时同时复用了 {recovery.get('copied_checkpoints', [])} 记忆检查点和 {recovery['copied_predictions']} 条已完成预测。原答案、判分及节点 ID 保持不变，没有重复生成或重新评分；此后只补齐未完成项。"]
        lines += ['', '预处理恢复记录：前一阶段运行保留在 `' + manifest['recovery_parent'] + '`；恢复时导入已完成笔记、分块及记录中列出的运行状态，源文本散列会重新校验。'
                  + f" {recovery['imported_api_records']} 条原调用日志已经并入本轮 API 表，不重复计数。最终主运行请求超时为 {manifest['request_timeout_seconds']} 秒，并发 {manifest['note_workers']}，数据、模型、笔记提示和核心算法保持一致。"]
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(args.output)


if __name__ == '__main__':
    main()
