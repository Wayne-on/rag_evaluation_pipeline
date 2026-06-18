# RAG Evaluation Pipeline

用于对比两套 RAG 系统，例如：

- 旧 embedding vs 新 embedding
- 旧知识库 vs 新知识库
- 不同 top_k / rerank / chunk 策略

它会输出：

- 检索指标：`Hit@k`、`Recall@k`、`Precision@k`、`MRR`
- 回答指标：`faithfulness`、`answer_relevancy`、`answer_correctness`、`context_precision`、`context_recall`
- 答案准确率：`answer_accuracy@threshold`
- 低分问题明细：`problem_cases.csv`
- 总报告：`eval_report.md`

当前内置 provider 是 `http_workflow`，适用于通过 HTTP POST 调用的 RAG 工作流。如果需要接入其他形式的系统，可以在 `src/rag_eval/workflow_client.py` 和 `src/rag_eval/judge.py` 里扩展 provider。

## 1. 安装

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

填写 `.env`：

```text
BASELINE_RAG_API_KEY=
CANDIDATE_RAG_API_KEY=
JUDGE_API_KEY=
```


## 2. 准备评估集

推荐使用 JSONL，一行一个问题：

```json
{"case_id":"case_001","question":"问题","reference_answer":"标准答案","reference_doc_ids":["标准文档ID或文件名"]}
```

示例文件：

```text
data/eval_set.example.jsonl
```

字段说明：

| 字段 | 必填 | 说明 |
| --- | --- | --- |
| `case_id` | 否 | 问题 ID，不填会自动生成 |
| `question` | 是 | 用户问题 |
| `reference_answer` | 建议 | 标准答案，用于 judge |
| `reference_doc_ids` | 建议 | 正确文档 ID / 文件名，用于检索指标 |
| `reference_contexts` | 否 | 标准上下文 |
| `tags` | 否 | 标签 |

也支持 CSV：

```text
data/eval_set.template.csv
```

## 3. 配置两条 RAG 系统

编辑：

```text
configs/eval_config.yaml
```

最常改的是这些字段：

```yaml
dataset_path: data/eval_set.example.jsonl

metrics:
  top_k_values: [1, 3, 5, 6, 10]
  baseline_chain: baseline
  candidate_chain: candidate

chains:
  - name: baseline
    provider: http_workflow
    endpoint: "https://your-rag-platform.example.com/v1/workflows/run"
    api_key_env: BASELINE_RAG_API_KEY
    question_input_key: query
    inputs:
      query: "{question}"

  - name: candidate
    provider: http_workflow
    endpoint: "https://your-rag-platform.example.com/v1/workflows/run"
    api_key_env: CANDIDATE_RAG_API_KEY
    question_input_key: query
    inputs:
      query: "{question}"
```

如果你的 workflow 输出字段不同，改这些路径：

```yaml
answer_paths:
  - data.outputs.answer

contexts_paths:
  - data.outputs.ref_contents

retrieved_doc_ids_paths:
  - data.outputs.ref_title
```

建议 RAG workflow 至少输出：

```json
{
  "answer": "最终回答",
  "ref_title": ["召回文档1", "召回文档2"],
  "ref_contents": ["召回片段1", "召回片段2"]
}
```

## 4. 先跑 3 条测试

```powershell
$env:PYTHONPATH="src"
python run_eval.py --max-cases 3
```

检查：

```text
outputs/parsed_results.csv
```

确认里面的：

- `answer`
- `retrieved_doc_ids`
- `retrieved_context_count`

都正常。

## 5. 跑完整 RAG 对比

```powershell
$env:PYTHONPATH="src"
python run_eval.py
```

主要输出：

```text
outputs/retrieval_summary.csv
outputs/retrieval_comparison.csv
outputs/case_comparison.csv
outputs/eval_report.md
```

## 6. 跑 LLM Judge

如果有一个 judge workflow/API，用来给答案打分，配置：

```yaml
judge:
  provider: http_workflow
  endpoint: "https://your-rag-platform.example.com/v1/workflows/run"
  api_key_env: JUDGE_API_KEY
  prompt_input_key: prompt
  input_text_key: input_text
  answer_paths:
    - data.outputs.ans
```

要求 judge 接收：

- `prompt`
- `input_text`

并输出：

- `ans`

复用已有 RAG 结果，只跑 judge：

```powershell
$env:PYTHONPATH="src"
python run_eval.py --skip-workflows --run-judge
```

输出：

```text
outputs/judge_scores.csv
outputs/judge_summary.csv
outputs/judge_comparison.csv
outputs/judge_case_comparison.csv
outputs/answer_accuracy_by_threshold.csv
outputs/problem_cases.csv
outputs/eval_report.md
```

## 7. 看结果

优先看这几个文件：

```text
outputs/eval_report.md
outputs/retrieval_summary.csv
outputs/judge_summary.csv
outputs/problem_cases.csv
```

常用判断：

- `Hit@k / Recall@k`：正确文档有没有被召回
- `MRR`：正确文档排得靠不靠前
- `answer_correctness`：答案和标准答案是否一致
- `answer_accuracy@0.8`：高质量正确答案占比
- `problem_cases.csv`：哪些问题需要重点排查

## 8. 常用命令

```powershell
# 跑 3 条 smoke test
$env:PYTHONPATH="src"
python run_eval.py --max-cases 3

# 跑完整 RAG 对比
$env:PYTHONPATH="src"
python run_eval.py

# 只复用已有结果重新算指标和报告
$env:PYTHONPATH="src"
python run_eval.py --skip-workflows

# 复用已有 RAG 结果，重新跑 judge
$env:PYTHONPATH="src"
python run_eval.py --skip-workflows --run-judge
```
