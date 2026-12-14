# Matched in-forward PyTorch benchmark

Ouro-1.4B ran in eager BF16 with SDPA on one H100. All 24 layers used the same rank-32 factors on pass four. The reference checkpoint, token sequences, attention, cache policy, and dense first pass were common to the five modes.

Across 2,048 held-out WikiText-2 positions, the in-forward dense logits exactly matched native Ouro. The in-forward correction exactly matched the hook-based correction. Perplexity was 9.618 for dense and 31.751 for the correction.

The factors were refitted from the persistent original calibration traces. The archived pilot recorded 31.760 perplexity for its rank-32 correction. Exact parity here compares the hook-based and in-forward paths using the same refitted factors.

![Paired changes in median decode latency](paired-latency.png)

| Batch | Context | Native dense (ms) | Dense in forward (ms) | Hook correction (ms) | In-forward correction (ms) | In-forward correction vs. dense in forward, paired % (95% interval) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 512 | 51.95 | 52.06 | 54.08 | 53.01 | +1.91% [+1.66, +2.05] |
| 1 | 8,192 | 52.34 | 52.48 | 54.08 | 53.07 | +1.13% [+0.96, +1.26] |
| 4 | 512 | 52.10 | 52.14 | 53.95 | 53.02 | +1.62% [+1.51, +1.87] |

Times are milliseconds per decode step. Each case used a warm-up and ten position-balanced paired repeats of 32 steps each. Percentage changes are medians of within-repeat ratios. Intervals bootstrap the ten repeats and describe variation within this machine session.

[Aggregated timings](timing.csv) · [Raw step times and order](timing-raw.json) · [Logit checks](parity.json)
