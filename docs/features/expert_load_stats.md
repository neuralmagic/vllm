# Expert-load statistics

Expert-load statistics count routed assignments by physical expert slot. They
are an opt-in diagnostic and do not enable expert placement balancing.

## Configuration

```bash
vllm serve MODEL --expert-load-stats-config \
  '{"enabled":true,"log_interval":1000,"window_size":100,"trace_output_dir":"./expert-load"}'
```

The fields are:

| Field | Default | Meaning |
| --- | --- | --- |
| `enabled` | `false` | Enable physical-slot collection. |
| `log_interval` | `1000` | Scheduler steps between interval summaries. |
| `window_size` | `100` | Maximum trace samples in a bounded writer batch. |
| `trace_output_dir` | `null` | Write JSONL trace and summary records to this directory. |

The JSON form and dotted CLI form are supported. Python callers can pass
`expert_load_stats_config` to `LLM` or `EngineArgs`.

An omitted config preserves the legacy EPLB balancedness setting. An explicit
empty config or `{"enabled":false}` disables statistics and takes precedence
over the legacy flag. A trace directory by itself does not enable collection.

## Physical slots and reporting

Each assignment is counted under the global physical slot selected for
execution. Static placement uses the resolved expert map; EPLB uses the slot
returned by its active map. The output includes per-layer count vectors and
rank labels. Summary cadence follows scheduler steps, including zero-token
steps. Summary-only collection arms the router counter on report steps; trace
collection arms it for every step. With EPLB enabled, the collector reads the
existing physical load pass; the router does not perform a second statistics
count update.

Setting `trace_output_dir` writes bounded JSONL batches. Trace rows identify the
scheduler step, layer, model role, and physical-slot count vector. Summary rows
include assignment totals and max-to-mean load ratio. Writer backpressure drops
trace samples while interval summaries continue. Shutdown drains batches that
have already been accepted by the writer.

The current trace writer retains at most `window_size` samples in each pending
batch. Reporting-window overlap, map-generation records, and per-slot map
snapshots are not included in this implementation slice.

## Support and limits

Explicit collection currently requires CUDA, a MoE target with expert
parallelism and EP size greater than one, and a non-monolithic `BaseRouter`
path with a resolvable physical map. Unsupported explicit configurations fail
during startup. Unsupported legacy configurations warn once and skip the new
collector. Legacy EPLB logging remains available when the new config is
omitted.

This implementation currently registers the target model. Draft-model
registration, EP-group reductions and leader-only reporting,
destination-rank balancedness, source-ownership providers for every supported
backend, shared retained history, map-generation tracking, Elastic EP
transitions, and the final per-slot JSONL schema are pending.
