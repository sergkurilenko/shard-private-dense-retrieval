Sergei Kurilenko
Moscow Institute of Physics and Technology (MIPT)
Dolgoprudny 141701, Russia
sergkurilenko@gmail.com

26 August 2026

To the Editor-in-Chief
Journal of Information Security and Applications

Dear Editor,

I submit the manuscript “SHARD: Cell-Keyed Residual Splitting for
Compartmentalized Alignment in Dense Retrieval” for consideration as a
research article in the Journal of Information Security and Applications.

Dense embeddings are now routine in semantic search and
retrieval-augmented generation, but a compromised vector store exposes
document geometry. The manuscript studies whether independent cell-local
orthogonal transforms can compartmentalize known-pair alignment better than
one globally shared transform. SHARD divides each PCA coordinate into a
public routing prefix and a keyed residual, then applies a cell-specific query
transform during reranking.

The paper makes deliberately bounded claims. It proves that the corrected
full-basis score is rank-equivalent to the raw dot product, while treating
shortlist selection as a separate empirical source of loss. A frozen
query-level non-inferiority analysis across ten BEIR/MIRACL configurations
finds mixed evidence: at the primary shortlist size of 200, macro nDCG@10
meets its margin but macro Recall@100 does not; multiplicity-controlled
case-level decisions are also mixed.

The adversarial evaluation goes beyond full-key recovery. It measures
minimum-norm, prior-assisted, and cell-adaptive recovery below full key rank,
uses a hash-disjoint auxiliary reference split, and evaluates semantic lookup
with an independent encoder. With eight and 64 in-cell pairs, the adaptive
observer reaches residual cosine 0.225 and 0.529, respectively. Semantic
lookup nevertheless remains close to the already informative public-prefix
baseline. A frozen 81-configuration ablation over prefix construction,
dimension, cell count, and partition rule finds no universally dominant
utility–leakage–cost design.

Further experiments audit targeted anchors, partial alignment, text
reconstruction, public-index leakage, cross-release linkage, and a formally
calibrated Gaussian-release control. They expose stable prefix, norm, and
within-cell Gram channels and therefore rule out claims of unlinkability,
differential privacy, or cancellable templates. A measured
ciphertext–plaintext CKKS implementation protects numerical query values;
block-SIMD packing reduces encrypted query upload by 74–87%, but the paper
does not extrapolate its local benchmark to an unimplemented network service
or claim that candidates and access patterns are hidden.

The earlier global SVD/rotation/PQ/CKKS construction is explicitly attributed
as prior work and retained only as a compact comparison. The cell-keyed
construction, scoring correction, adaptive and partial-alignment attacks,
cross-release audit, design ablation, and multiplicity-controlled
non-inferiority study are the contributions of the present manuscript.

The accompanying frozen artifact contains source code, frozen protocols,
protocol amendments, exact configurations, per-query and per-seed outputs,
bootstrap intervals, and figure-generation scripts. The paper-specific public
repository is available at
https://github.com/sergkurilenko/shard-private-dense-retrieval.

An earlier version of this study is available as arXiv:2606.27976. The journal
manuscript uses the revised title stated above and corrects and extends the
experimental analysis. This manuscript is not under consideration elsewhere.

I have no competing interests to declare, and the work received no specific
external funding.

Thank you for considering this work.

Sincerely,

Sergei Kurilenko
