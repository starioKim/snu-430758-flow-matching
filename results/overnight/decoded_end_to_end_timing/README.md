# Matched clipped-pixel CPU latency

This run uses the five archived checkpoints per dataset for the official MNIST and Fashion-MNIST complements. It starts from resident Gaussian input tensors and times production of float32 clipped pixels. The measured work includes two midpoint velocity evaluations and inverse normalization for the direct 784D arm. The two decoded 32D flows use two midpoint evaluations, inverse PCA, and clipping. The affine arms include Gaussian CDF routing, inverse CDF, affine mapping, inverse PCA, and clipping. The local-mean arm additionally decodes its conditional mean residual. The affine methods use no neural evaluations, but routing and decoding still take time.

All 32D arms receive the same archived Gaussian starts. The direct 784D arm receives its archived independent starts. Fitting, model loading, drawing the initial noise, and scoring are outside the timed region. Each seed uses six warmups and 24 timed requests per method and batch size, with all method–batch combinations shuffled each round. The CPU reports two threads for each numerical backend, with two distinct cores pinned on a single Intel Xeon Gold 6542Y.

Run with the installed project dependencies and the archived complement checkpoints:

```bash
MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 \
  taskset -c 0,1 python time_decoded_generators.py
```

Use two available physical cores on one socket. Timing is specific to this hardware and the archived NumPy/PyTorch implementations.

| Dataset | Batch | Direct 784D velocity | Decoded 32D velocity | Decoded 32D global | Affine PCA | Affine + local mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MNIST | 1 | 0.137 | 0.125 | 0.116 | 0.099 | 0.150 |
| MNIST | 32 | 0.291 | 0.189 | 0.191 | 0.142 | 0.321 |
| MNIST | 1024 | 3.814 | 1.297 | 1.312 | 1.157 | 2.230 |
| Fashion-MNIST | 1 | 0.134 | 0.121 | 0.127 | 0.101 | 0.153 |
| Fashion-MNIST | 32 | 0.295 | 0.195 | 0.192 | 0.144 | 0.328 |
| Fashion-MNIST | 1024 | 3.814 | 1.311 | 1.313 | 1.157 | 2.229 |

Values are median milliseconds per batch across the five seed-wise medians. The affine local-mean arm is about 1.71× faster than the direct flow at batch 1024 and has higher latency in this run at batches 1 and 32.

For each seed and method, the runner checked all 3,072 official audit outputs before timing. It reproduced the affine pixel arrays from the archives, and the decoded flow pixels from independent NumPy and PyTorch inverse-PCA calls. Both flow arms also reproduced their archived sliced Wasserstein scores. The direct arm reproduced the frozen audit function's clipped pixels and each archived clipping statistic. The original direct lock stored those statistics and the model checksum, but did not store historical output pixels or hashes. All comparisons in this run had zero observed discrepancy.
