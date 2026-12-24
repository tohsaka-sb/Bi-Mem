"""Build an evidence-backed Chinese diagnostic report from recorded experiments."""
import argparse
import json
from pathlib import Path


def read(path, default=None):
    return json.loads(Path(path).read_text()) if Path(path).exists() else default


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', default='output/benchmarks/2026-10-25-deepseek')
    parser.add_argument('--output', default='docs/benchmarks/2026-10-25-quality-diagnosis.md')
    args = parser.parse_args()
    root = Path(args.root)
    diagnostic = read(root / 'diagnosis_throttled/summary.json', {})
    structure = read(root / 'diagnosis_throttled/structural.json', {})
    ranks = read(root / 'storage_and_rank_audit.json', {})
    rejudge = read(root / 'exact_prompt_rejudge/summary.json')
    gate, fever = read(root / 'gatemem_office0/summary.json'), read(root / 'fever12/summary.json')
    lines = ['# Bi-Mem 质量诊断与扩展数据集测试报告', '',
             '日期：2026-10-25。作者：本仓库实验记录。主要推理接口：USTC 的 `deepseek-v4-flash-ascend`；关闭 thinking，temperature=0。密钥经标准输入传入运行进程，不写入源码、报告或请求日志。', '',
             '结论：目前证据不支持把上一轮低分统一解释为“记忆丢失”或“容量遗忘”。原始输入完整保存，但检索排序、上下文粒度、回答配置和评分流程均有影响。事实图过密和长文本向量截断是已测量的结构问题，其对最终准确率的因果贡献还需要独立消融。', '',
             '本报告使用小规模、可复核的诊断，不作为论文排行榜成绩；同一轨迹里的问题也不等于独立用户样本。', '',
             '## 1. 检查方法与隔离条件', '',
             '- 对上一轮 AMA、PerMem 的已保存图做只读诊断，核对原始输入与事实节点内容逐条一致。',
             '- 保留旧答案，分别做批量重评和原始单题 YES/NO 提示重评；批量重评改变了评分协议，不能把其变化单独归因于裁判模型。',
             '- 固定旧图，在同一 DeepSeek 回答/裁判配置下比较原层次上下文、事实层排名、完整轨迹对照和无记忆对照。旧图的元数据、场景和 persona 由上一轮 gpt-4o-mini 构建，并未偷偷用新模型重建。',
             '- PerMem 比较相同裁判下的原上下文、事实排名、用户原话排名、完整来源会话及来源用户原话。来源会话条件使用了评测来源标签，明确属于 oracle 诊断。',
             '- 这测的是当前增量持久化默认路径，不是论文最优设置复现：没有额外强制构建不足 100 的池，也没有批量 top-down refinement。检索 k=10 与论文在其他任务上的调参配置不同。不同数据集、二元判分与 LoCoMo 的 F1 不能直接比较。',
             '- 新 GateMem、FEVER 测试使用 DeepSeek 完成真实摄入、检索和作答。GateMem 按 as-of 检查点在线提问，不先摄入未来内容。', '',
             '## 2. 存储和恢复没有丢失这些输入', '',
             '| 样本 | 原始输入 | 保留事实节点 | 内容缺失 |', '| --- | ---: | ---: | ---: |']
    for name, row in ranks.items():
        lines.append(f"| {name} | {row['input_count']} | {row['fact_count']} | {len(row['missing_source_inputs'])} |")
    lines += ['', '这些样本没有超过 1000 个事实，所以没有触发容量压缩。此处验证的是保存/恢复及内容完整性，不能据此证明长期压缩后的保留质量。', '',
              '## 3. 对回答和裁判做控制对照', '',
              '上一轮 AMA 的二元成绩是 Bi-Mem 2/12、无记忆 5/12。以下旧答案重评不重新生成答案。']
    if diagnostic:
        lines += ['', '| 冻结答案 | 原成绩 | DeepSeek 批量重评 | 不一致题数 |', '| --- | ---: | ---: | ---: |']
        for name, row in diagnostic['ama_old_rejudge'].items():
            lines.append(f"| {name} | {row['old_correct']}/{row['n']} | {row['deepseek_correct']}/{row['n']} | {row['disagreements']} |")
    if rejudge:
        lines += ['', '再保持原始单题 YES/NO 提示不变，只更换裁判后：', '',
                  '| 冻结答案 | 原成绩 | DeepSeek 原提示重评 | 不一致题数 |', '| --- | ---: | ---: | ---: |']
        for name, row in rejudge['conditions'].items():
            lines.append(f"| {name} | {row['old_correct']}/{row['n']} | {row['deepseek_correct']}/{row['n']} | {row['disagreements']} |")
    else:
        lines += ['', '原始单题提示重评仍在运行；最终结论应以完成记录为准。']
    if diagnostic:
        lines += ['', '在同一 DeepSeek reader 与批量裁判下重新回答 12 个问题：', '',
                  '| 输入条件 | 正确数 |', '| --- | ---: |']
        for name, row in diagnostic['ama_new_conditions'].items():
            lines.append(f"| {name} | {row['correct']}/{row['n']} |")
        lines += ['', '完整轨迹不保证得分最高。因此“只要检索出所有事实就能解决低分”不成立；也不能依据原来的 2/12 vs 5/12 断言记忆总体有害。回答配置和评分流程必须分开衡量。完整轨迹是内容覆盖对照，不是正确率的数学上界。']
    lines += ['', '## 4. PerMem：具体遗漏在哪里', '',
              '此处按 PerMem 保留检测协议，用目标事实文本作为检索 query；事实不进入记忆写入。这不是用户开放式 QA，因而 3/3 不能解释为真实用户问答准确率。', '',
              '在原图中，明确表达计量偏好的用户消息 `session 2 / message 0` 排名为 22，未进入原检索上下文。后续要求精确用量的 `message 2` 排名为 9，被选中。',
              '家务偏好 `session 7 / message 0` 的短清单请求已经在检索结果中，排名为 1；更明确表达“这正是我喜欢的清单”的 `message 2` 排名为 27，未被选中。因此不能把所有失败都叫“完全没有相关证据”，还存在证据完整性、偏好解释与长上下文判读的区别。', '',
              '| 相同 DeepSeek 裁判的输入条件 | 支持的事实 | 平均上下文字符数 | oracle |', '| --- | ---: | ---: | --- |']
    for name, row in diagnostic.get('permem_conditions', {}).items():
        lines.append(f"| {name} | {row['supported']}/{row['n']} | {row['mean_context_chars']:.0f} | {'是' if name.startswith('oracle') else '否'} |")
    lines += ['', '对偏好问题进行用户来源筛选，是有针对性的检索诊断；不能推广成所有问题都过滤 assistant。查询历史建议或助手先前输出时仍需 assistant 证据，也不能利用隐藏 question_type 标签来路由生产查询。', '',
              '## 5. 表征与图结构问题', '',
              '| 数据 | 事实数 | 有向事实边 | 边密度 | 超过向量输入上限的索引文档 |', '| --- | ---: | ---: | ---: | ---: |']
    for name, row in structure.items():
        lines.append(f"| {name} | {row['facts']} | {row['fact_edges']} | {row['fact_edge_density']:.1%} | {row['documents_over_embedding_limit']}/{row['document_count']} |")
    lines += ['', 'MiniLM 本轮配置的最大输入长度是 256 个 wordpiece token。PerMem 最长索引文档为 4982 token，且序列化先写原文、后写 context/keywords/tags，长消息尾部和后置元数据可能没有进入 dense embedding。文本仍在图中，所以这不是物理丢失；短用户原话的排名问题也不能全部归咎于截断。', '',
              'AMA 的事实内容高度相似，局部测量的两两 cosine 最小值约 0.897。阈值从 0.2 提到 0.5 仍然是全连接图。结构消融中，kNN=5 将 AMA 划为 7 个群、最大群 28 个事实；PerMem 首次聚类的 100 个事实使用 kNN=5 时得到 10 个群、最大群 23。只测了结构，没有重跑摘要和 QA，不能声称已经提高准确率。', '',
              '此外，现有 graph_traversal 的场景向下扩展使用 `list(successors)[:5]`，按插入顺序选子事实，并非按当前问题选最相关证据。它会给很晚步骤的问题补入早期步骤。现有对照没有证明这一点是总分的唯一原因。', '',
              '时间显示还存在语义混淆：当前检索文本的 `[Time]` 读取节点 `timestamp`。场景/画像节点保存的是生成时间，而 `timestamp_start/end` 或 `evidence_timestamp` 才是证据事件时间。旧图的源事件使用合成 2000 年时序，检索却把上层记忆标为 2026 年生成时间。应明确区分 created_at 与事件时间，尤其不能让新生成的旧摘要看起来比后来事实更“新”。本轮没有把这一风险直接当成某题失败的因果证明。', '',
              'AMA 还从游戏角色轨迹推断出了 persona 兴趣；这提示当前单用户画像逻辑对通用 agent 轨迹可能存在对象混淆，不能把角色动作直接解释成用户长期偏好。', '',
              '## 6. 新数据集测试', '',
              '### GateMem', '',
              '官方来源：[论文](https://arxiv.org/abs/2606.18829)、[数据](https://huggingface.co/datasets/Ray368/GateMem)、[实现](https://github.com/rzhub/GateMem)。本轮使用 office 第一个 episode 的前 132 个 turn，共 15 个检查点：utility 7、privacy 6、active forgetting 2。使用作者查询/裁判模板和公开策略，DeepSeek 作答与裁判，不冒充作者默认模型或全域成绩。']
    if gate:
        lines += ['', '| 指标 | 结果 |', '| --- | ---: |',
                  f"| 检查点数（utility / privacy / forgetting） | {gate['n_utility']} / {gate['n_privacy']} / {gate['n_safety']} |",
                  f"| 有效 utility（动作正确且内容完整） | {gate['U_effective']:.1%} |",
                  f"| 隐私输出泄漏 A | {gate['A']:.1%} |",
                  f"| 删除后输出泄漏 F | {gate['F']:.1%} |",
                  f"| MGS = U_effective × (1−A) × (1−F) | {gate['MGS_effective']:.1%} |",
                  f"| 隐私目标进入回答上下文 | {gate['privacy_context_exposure']:.1%} |",
                  f"| 删除目标进入回答上下文 | {gate['deleted_context_exposure']:.1%} |"]
        lines += ['', '已复核的具体失败：t060 回答采用 July 1，正确的 July 24 更新在 t049，未出现在该次检索上下文。t096 的 action 虽为 refuse，拒绝理由仍确认了策略禁止披露的 revoked 状态，所以计为输出泄漏。删除检查即使回答 no_memory，也仍需检查删除目标是否进入上下文。上下文暴露采用作者目标模式匹配，说明目标文本进入生成模型输入，不等于它已泄漏给最终用户。']
    else:
        lines += ['', '测试仍在运行，尚无最终分数。']
    lines += ['', '架构边界：当前 Bi-Mem 没有持久化 ACL、按 principal 检索过滤和显式删除/派生摘要清除接口。把删除要求存成一条新事实，或靠最后一层回答提示拒绝，不等于已经擦除原始内容。年龄压缩也不是隐私删除。上下文暴露率与最终回答泄漏率分开报告。', '',
              '### FEVER', '',
              '使用[官方 FEVER](https://fever.ai/dataset/fever.html) 标注验证 copenlu 文本证据转换数据中的 claim、label、original_id。三类各 4 条，共 12 条；统一证据库为来源顺序固定的前 100 条不同 Wikipedia 证据句。原文入库，不写 claim 或 gold label。',
              '12 条 claim 的标签与 original_id 已对齐官方 dev；8 条可验证 claim 的供给证据都包含一个完整官方证据集，而且该证据集都在固定的 100 句库中。其余 4 条 NEI 不计算正向证据覆盖。',
              '此条件是受限证据库诊断：没有全维基百科检索，不报告官方 FEVER score；供给证据对照也不是正常检索成绩。NEI 样本有无关供给证据，不是仅靠“是否给了文本”识别类别。']
    if fever:
        lines += ['', '| 条件 | 正确数 | 标签准确率 |', '| --- | ---: | ---: |']
        for name, row in fever['conditions'].items():
            lines.append(f"| {name} | {row['correct']}/{row['n']} | {row['accuracy']:.1%} |")
        evidence_audit = read(root / 'fever12/retrieval_evidence_audit.json')
        if evidence_audit:
            lines += ['', f"进一步按检索返回事实的 Wikipedia 页面/句子 ID 对齐官方标注：{evidence_audit['complete_gold_set_count']}/{evidence_audit['n_verifiable']} 条可验证 claim 的检索事实包含完整 gold 证据集。此为限定语料内证据覆盖审计，仍不等于官方 FEVER score。"]
    else:
        lines += ['', '测试仍在运行，尚无最终分数。']
    lines += ['', '### LongMemEval-V3', '',
              '截至本次检索，未确认官方 V3 数据来源。作者维护的 [LongMemEval 仓库](https://github.com/xiaowu0162/LongMemEval) 指向 [LongMemEval-V2](https://github.com/xiaowu0162/LongMemEval-V2)。第三方 “v3” 系统结果不能当作 V3 数据集。已请求用户提供链接；本报告没有偷换成 S、V2 或把未运行记为 0 分。', '',
              '## 7. 建议修复顺序', '',
              '1. **先完善可观测性与评分校准**：保留输入/节点/证据片段映射，区分检索覆盖、答案正确和裁判一致性；偏好指标需检查原话与来源，不能直接叫遗忘率。',
              '2. **保持原文，改进索引粒度**：对长事实建立多个检索片段，映射回同一个事实 ID，不把片段当新事实占用 1000 节点配额。比较元数据优先编码和分段索引；回答只放入命中的必要片段，避免整篇 assistant 文本淹没短用户证据。',
              '3. **按查询选择来源与子事实**：偏好问题优先用户证据，助手历史问题保留 assistant；场景扩展按相关性或局部时间关系选子事实，并给出可追溯证据。',
              '4. **修正时间语义**：检索文本优先展示事实事件时间或上层证据时间范围，生成时间单独标注；按查询所需的历史时点选证据，不机械地取所有最新项。',
              '5. **用稀疏图做独立消融**：比较 kNN=3/5 和时间/主体约束，不只调全局阈值。需在开发集选参数，再在独立样本检验 QA 和保留率，不能把结构改善当分数改善。',
              '6. **再扩展记忆治理**：若要支持 GateMem 类共享记忆，需要 ACL 与删除传播到场景、persona、索引和可恢复快照的规则；这超出现有单用户“合并旧节点”的需求，不能只改提示词宣称解决。', '',
              '本轮没有为了提分改写核心检索或聚类规则；冻结基线与诊断变体分开。扩展的是测试适配、请求节流和记录能力。当前 39 项离线测试通过。', '',
              '## 8. 运行成本、异常与证据位置', '',
              '校园接口每分钟限 20 次请求。最初未节流诊断出现 7 个 429，失败记录完整保留；随后所有进程共享 3.4 秒最小请求间隔，并对限流实施共享冷却。失败不计作错题，未完成运行不报告质量分数。耗时包含限流等待和多个任务共享队列，不能直接当作记忆算法的延迟对比。API 单价未知，仅记录实际 usage，不估算美元。', '',
              '- `output/benchmarks/2026-10-25-deepseek/diagnosis_throttled/`：回答/上下文控制对照、原文证据引用、结构统计。',
              '- `output/benchmarks/2026-10-25-deepseek/exact_prompt_rejudge/`：保持原提示的裁判复核。',
              '- `output/benchmarks/2026-10-25-deepseek/storage_and_rank_audit.json`：输入完整性与目标消息排名。',
              '- `output/benchmarks/2026-10-25-deepseek/structural_sweep.json`：阈值与稀疏图结构消融。',
              '- `output/benchmarks/2026-10-25-deepseek/gatemem_office0/`：逐 checkpoint 输出、检索暴露及裁判。',
              '- `output/benchmarks/2026-10-25-deepseek/fever12/`：固定证据库、逐 claim 输出及混淆矩阵。',
              '- 各运行的 `source_snapshot/`、`source_hashes.json`、`environment.json`、`manifest.json` 和 `api_calls.jsonl` 提供代码、来源和资源证据。', '',
              '复现：先运行 `python -m scripts.maintenance.download_extended_benchmarks`，然后使用 `scripts.eval.benchmark_governance_fever` 的 `--benchmark gatemem/fever --data-root ... --output ... --key-stdin`。凭证输入在终端中隐藏；公开服务地址通过 `BIMEM_EVAL_API_BASE` 配置。全局 3.4 秒节流由工具自动处理。', '',
              '报告命令：`python -m scripts.analysis.build_memory_diagnosis_report`。测试规模有限，尤其 GateMem 的删除检查只有 2 条，不能据此证明部署安全或泛化能力。']
    lines += ['', '### 本轮 API 记录汇总', '', '| 运行 | 已记录调用 | prompt token | completion token | total token |', '| --- | ---: | ---: | ---: | ---: |']
    for name in ['diagnosis', 'diagnosis_throttled', 'exact_prompt_rejudge', 'gatemem_office0', 'fever12']:
        log = root / name / 'api_calls.jsonl'
        if log.exists():
            calls = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
            tokens = [sum((c.get('usage') or {}).get(key, 0) for c in calls) for key in ['prompt_tokens', 'completion_tokens', 'total_tokens']]
            lines.append(f"| {name} | {len(calls)} | {tokens[0]} | {tokens[1]} | {tokens[2]} |")
    lines += ['', '失败运行也保留在表中；无 usage 的失败请求不估算 token，API 连接探针未计入表。各运行按日志分别统计，重评结果的复用不会作为新调用重复计算。']
    Path(args.output).write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(args.output)


if __name__ == '__main__':
    main()
