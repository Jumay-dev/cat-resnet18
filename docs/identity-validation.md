# Cat identification validation

The release uses model B, a triplet-trained ResNet-18 with 128-dimensional embeddings. Ten enrollment photos form each cat's centroid. The calibration set contains 30 known photos and 85 unfamiliar identities. Each candidate's similarities to unfamiliar calibration photos determine its normalization. A per-cat cutoff applies to the candidate with the highest standardized similarity.

| Cat | Cosine cutoff (rounded) | Correct accepts on ten known queries |
| --- | ---: | ---: |
| 0185 | 0.871428 | 6 |
| 0190 | 0.456613 | 10 |
| 0454 | 0.885418 | 10 |

B returned the correct identity for 26 known queries and rejected four. It rejected all 15 unfamiliar pilot queries. A larger evaluation with one photo per held-out unfamiliar identity produced 16 false accepts in 200 queries (8.0%, exact 95% interval 4.64%–12.67%).

Frozen MegaDescriptor accepted 9 of the same 200 unfamiliar queries. Its interval overlapped B's, and it correctly accepted 19 of 30 known queries with three wrong identities. B remains the reference for this release. These measurements cover the three enrolled cats and the sampled photos. Capture dates were unavailable for cats 0185 and 0190.

The included enrollment examples and held-out gallery photos of 0185 and 0190 come from the same [Cat Individual Images collection](../data/SOURCE.txt) as the binary classifier samples.
