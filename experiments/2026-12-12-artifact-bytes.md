# Preserve measured artifact bytes

Before final publication on December 12, comparing working files with the Git
index exposed CRLF-to-LF conversion of experiment JSON. The original hashes were
computed from actual Windows file bytes; line-ending normalization changed the
published bytes without changing parsed JSON values.

The December 12 JSON/log evidence now has explicit `-text` attributes so Git
preserves its measured bytes. The frozen CLIP diagnostic fixture in
`tests/fixtures/clip_diagnostic.json` is preserved for the same reason.
Source code continues to use LF. The final staged
blobs were checked byte-for-byte against their working artifacts before commit.
This corrects representation, not experiment values; earlier commits containing
normalized evidence must not be used to verify the raw artifact hashes.

For future runs, choose a fixed serialization before computing hashes, or mark
immutable outputs to preserve bytes before staging. Do not recompute historical
measurement hashes merely to conceal an unexplained publication transform.
