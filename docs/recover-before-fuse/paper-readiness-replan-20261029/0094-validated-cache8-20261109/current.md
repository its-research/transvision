# 0094 validated-cache8 authorized execution

User explicitly selected “使用已验证的缓存版启动，接受目前未达到80%降时。” on2026-11-09. This replaces the prior no-restart condition for0094 only; it does not authorize unrelated task changes or new automatic retries.

Started112 at2026-11-09 16:12:45 BJT, container83e0342296fe30d6adb1977d48bb4b2a51fa4d0269a6271c6d79833665fb4c66. Root `/home/lbin/rbf0094-validated-cache8-once-20261109`. Old0094 container8abe0321… remains stopped; original files and results preserved.

Reuses all five exact SHA-bound cache8/pool/trajectory helpers from the completed0087 comparison. New0094 runner SHA5b930412d66bfd20b31acee30997b9a591349274dfb34f77c68f0981641b3e52. Reversing the bridge and scratch path changes restores the original0094 runner exactly. Original198events,11314factor rows, all six oracle checks,1e-8/1e-4 tolerances, metadata/model/input admission and final source checks retained. Eight processes are configured; actual worker creation occurs only when the numerical bridge begins and workers receive jobs. No claim of80% acceleration.

System disk only8.73GB free, below original10.74GB decoded-scratch admission. No failed files were removed. New scratch `/dev/shm/rbf0094-validated-cache8-once-20261109` has13.46GB free against10.74GB required, retaining the original8GiB reserve and frozen compressed/decoded SHA checks. Persistent output separately admits8GiB+64MiB free; RAM available28.33GB. No active containers/GPU compute at launch, no added CPU/RAM/thread caps, GPU not disabled. Original frozen Docker image and security settings retained. Scratch is temporary RAM-backed storage; output reports remain on persistent disk, original compressed input remains preserved.

At16:12:56 BJT same container confirmed running; original input readback log reached32000files. Numerical completion not yet claimed. Preparation and launch receipts saved alongside this note; local transport alone is not final SHA acceptance. No retries on new failures.
