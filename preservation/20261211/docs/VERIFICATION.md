# Preservation verification

The December 11 snapshot passed the following checks:

- All **600,560 payload files** are covered by manifests: **19 groups**, **43 archive parts**, approximately **26.43 GB compressed**.
- Every decompressed archive member matches its SHA256 and size. The TeX-cache supplement also passed restoration and preview compilation.
- All **45 Git LFS objects** were independently downloaded from GitHub and hashed, including the two large inventory/member manifests. Downloaded archive-part hashes also match the packing manifests.
- A restoration into a temporary directory reproduced all **45 main comparison cells**, their answer/label hashes and all **34,065 answer-transition pairs**. Original scratch result files were not used as replay inputs.
- Both Results preview PDFs build after restoring the included TeX cache. The first empty-cache attempt failed; its status remains in the replay record and the successful follow-up is recorded separately.
- All **15 selected frozen checkpoint references** match their saved hashes. Nine public model dependencies have exact file fingerprints and recorded revisions.
- The manuscript snapshot matches the source at completion. The outbound credential scan has no unresolved findings; two upstream sandbox-CI test utility files were excluded.

See [ARCHIVE_STATUS.json](../ARCHIVE_STATUS.json), [the individual reports](../manifests/) and [recovery instructions](REPRODUCE.md).

Existing limitations are retained explicitly: the full paper references a missing `figures/visual-rag.drawio.png`, and B361 matched all-method timing did not complete. Public base weights and the container image are recovered using pinned upstream identities. This snapshot preserves the current study, including these gaps.
