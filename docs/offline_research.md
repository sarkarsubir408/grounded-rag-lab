# Offline engineering follow-up to PR #2

Base `7535794`. These are separate experiments. No changes to production,
the public benchmark, calibration, held-out data or reserved questions.

## What would a model catch that word matching misses?

The [12 synthetic examples](../experiments/support_draft.json) are AI-authored
drafts with one claim per example. Every supplied source is a citation and
every ID exists. There are no missing-link, retrieval, answer relevance or
abstention tests here. Keep the production ID check for citation integrity.

The comparison uses the existing lexical containment function and cosine
similarity from the existing MiniLM encoder. Both accept a link at 0.50 or
above and accept a claim if **any** link passes. The common cutoff is a
fixed diagnostic choice, with no fitting or assumption of equal scales.
The scoring function receives only claim and passages. References are
compared afterwards. A claim needs full support across the cited set.
A contributing link need only establish one material part. A conflicting
source alone contributes no support. The two target labels therefore differ.

| Measure | Lexical | MiniLM |
|---|---:|---:|
| Claim agreement | 5/12 | 6/12 |
| Claim false accepts | 5/7 | 5/7 |
| Claim false rejects | 2/5 | 1/5 |
| Link agreement | 10/15 | 11/15 |
| Link false accepts | 3/6 | 3/6 |
| Link false rejects | 2/9 | 1/9 |

See [pair scores](../experiments/support_results.json). MiniLM recovered
D03 (bike/bicycle) but missed D02 (fortnight). Both passed D06–D10,
including negation, a wrong fee, conflicting times, and unsupported
qualifiers. D04 and D08 expose why checking the best single link cannot
establish joint support. Passing D04 does not demonstrate reasoning across
sources. **Keep both as research.** These results describe engineered
examples without independent human labels. Do not use them as an accuracy
claim, a threshold search or a replacement for the lost M7 run.

To reproduce, use the CPU lock and an already cached
`sentence-transformers/all-MiniLM-L6-v2` revision
`1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. From the root run
`python scripts/compare_support.py`. It sets offline mode before loading
the model and prints JSON. No judge or generated answer is involved.

For review, hide the draft labels and scores, present claim and citations,
then collect a support category (full, partial, unsupported, contradicted)
and the IDs contributing positive evidence. Record disagreements and
assistance. These viewed drafts can only become development material.

## What is the cost of an actual cache hit?

Medians of three runs in milliseconds, Linux x86_64, Python 3.11, two
CPU quota, 8 GiB limit, OMP_NUM_THREADS=2. Synthetic repeated vocabulary,
81 words per chunk. Warm model, local temporary storage, no startup,
network, document parsing or query time. A warm hit includes key creation,
full record equality, fingerprint verification, disk reads and BM25 rebuild.
File caching, hardware and workload affect timings. Raw load omits key and
equality checks. Speedup compares rebuild to the complete warm hit.

| Encoder | Chunks | Rebuild | Raw load | Warm hit | Speedup |
|---|---:|---:|---:|---:|---:|
| Hashing | 100 | 7.19 | 2.69 | 3.40 | 2.11× |
| Hashing | 1,000 | 70.14 | 29.19 | 33.29 | 2.11× |
| Hashing | 5,000 | 353.94 | 166.46 | 215.51 | 1.64× |
| Hashing | 10,000 | 792.72 | 406.67 | 491.65 | 1.61× |
| ONNX | 100 | 715.69 | 2.16 | 4.64 | 154.24× |
| ONNX | 500 | 3774.98 | 9.82 | 14.43 | 261.61× |

[Hashing](../experiments/cache_hashing.json) and [ONNX](../experiments/cache_onnx.json)
include save times and bytes. At 10,000 chunks the hashing entry used
25,465,934 bytes. No evidence here about search scalability or ANN quality.
The second run used optional FastEmbed 0.10.0 with cached Qdrant MiniLM
ONNX, observed snapshot `d13954661f83248295ba75c1ed411eef3b7b936e`.
FastEmbed does not enforce this revision. These numbers do not predict
the pinned Sentence Transformers runtime. No optional package is needed by CI.

```sh
python scripts/run_persistence_benchmark.py --sizes 100 1000 5000 10000
python scripts/run_persistence_benchmark.py --fastembed --sizes 100 500
```

Keep the bundled cache opt-in. The app rebuilds on corrupt or mismatched
entries and avoids writing through linked entries. A malicious writer
can replace vectors and recompute the manifest. Use an owner-only cache
directory with trusted ancestors. Disable caching on shared or untrusted
storage and rebuild from the trusted corpus. Old caches may include
previously uploaded text. Review and retire them privately. The changes
do not erase existing files. No shared artifact distribution is required
today. If added, require a separately trusted signed digest before parsing,
test substituted manifests and revoked keys, and document key rotation.
A key saved beside the cache would not establish that trust.
