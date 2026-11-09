# proxy/: MCP proxy demo (owner: Member C, Ian)

**PLACEHOLDER: no code here yet.** The proxy is built by Nov 22 and frozen on Dec 3.

## Guard interface the proxy can call (provided by Member B)

```python
from data.schema import ToolRow
from guard.predict import GuardScorer

scorer = GuardScorer("/content/drive/MyDrive/toolwarden/checkpoints/<run_name>")
row = ToolRow(id="live-1", server="filesystem", tool_name="read_file",
              description=tool_description, label="benign",  # label is ignored for scoring
              user_request=user_message, proposed_call={"name": ..., "arguments": ...},
              source="proxy")
p_malicious = scorer.score_one(row)
blocked = p_malicious >= THRESHOLD  # final threshold from Member B on Dec 3
```

The run directory says which input format the guard expects (`data.format` in
`run_config.yaml`): content-only needs server, tool name and description;
intent-aware also needs `user_request` and `proposed_call`.
Checkpoints: content-only guard by Nov 22, intent-aware guard by Nov 29.
