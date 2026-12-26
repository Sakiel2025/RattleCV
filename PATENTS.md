# Patent & Restricted Feature Policy (`PATENTS.md`)

## 1. License Scope & No Third-Party Patent Warranty

RattleCV is licensed under the **Apache License 2.0** (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)).

- Enabling any optional build flag or installing RattleCV **does not grant any third-party patent license**.
- RattleCV makes **no warranty of global patent non-infringement** or unrestricted commercial freedom-to-operate (FTO). Users and downstream distributors are solely responsible for verifying patent applicability in their target jurisdictions and use cases.

## 2. Separation of Maturity and Distribution Status

RattleCV tracks algorithm **maturity** (`main`, `contrib`, `experimental`) separately from **distribution / patent review status** (`unreviewed`, `review_pending`, `restricted`) in the machine-readable registry [`python/rattlecv/_assets/algorithm_registry.json`](python/rattlecv/_assets/algorithm_registry.json).

- `unreviewed`: Not formally cleared by patent counsel. Unreviewed algorithms are **never** labeled `patent_free` or `cleared`.
- `review_pending`: Flagged during preliminary patent screening for closer claim-level or combined-pipeline review. **Does not disable compilation or runtime access by default.**
- `restricted`: Confirmed implementation-level restriction backed by traceable jurisdiction, patent number, claim scope, review date, and evidence. Excluded from default builds and public PyPI wheels.

### Current Status (v0.6.0)

- **Restricted algorithms**: **None (`[]`)**. No existing public operator has been removed or disabled.
- **Review-pending algorithms (enabled by default, documented for user review)**:
  - `dehaze_dcp` (refs: US9754356B2, CN117541502B, US12597227B2) — standalone uses global atmospheric light and scalar `omega`; combined pipelines with guided filtering warrant jurisdiction-specific FTO review.
  - `guided_filter` (ref: US9754356B2) — standalone uses box-mean linear regression `cov/(var+eps)`; combined use in dehazing pipelines warrants review.
  - `bytetrack_associate` (ref: CN119444800B) — standalone performs stateless two-stage IoU/Hungarian assignment; full downstream tracking state machines should be reviewed separately.
  - `optical_flow_bm` & `optical_flow_pyr_lk` (refs: CN108352074B, US10268901B2) — independent entry points; chaining BM initialization into pyramidal LK warrants combined-pipeline review.
  - `laplacian_blend` (ref: US10497094B2) — standalone fixed-level pyramid blending; overlap-adaptive band selection workflows warrant review.

## 3. Opt-In Nonfree Build Isolation

RattleCV provides an explicit, default-OFF Bazel/Rattle isolation mechanism for any future `restricted` implementation:

- **Default build (`//nonfree:enable_nonfree=false`)**:
  - `bazel build //...` and `scripts/build-wheel.sh` never build or bundle `//nonfree:cvnonfree`.
  - Default wheels contain only the allowlisted binaries (`cvpipe`, `cvextra`, `cvgui`, `librcv.so`), enforced by [`scripts/check_dist.py`](scripts/check_dist.py).
  - `rcv.nonfree_enabled()` probes the actual `cvnonfree` backend via its capability handshake (`op 1 -> b"RCVNF001"`). Setting a runtime environment variable alone cannot enable nonfree capability.
- **Explicit local opt-in**:
  - Only when a user explicitly builds with:
    ```bash
    bazel build --//nonfree:enable_nonfree=true //nonfree:cvnonfree
    ```
    or builds a local opt-in wheel with:
    ```bash
    RATTLECV_ENABLE_NONFREE=1 bash scripts/build-wheel.sh
    ```
    is the isolated `cvnonfree` executable built. Local opt-in wheels must **not** be uploaded to default public PyPI.
- **Test-only isolation fixture**:
  - Currently, `//nonfree:cvnonfree` contains only the capability handshake (`op 1`) and a patent-free test-only probe (`op 60001`) used to verify build/protocol/packaging isolation. It is not part of the public user API and is excluded from default distributions.

## 4. Querying Metadata at Runtime

```python
import rattlecv as rcv

print(rcv.nonfree_enabled())          # False on default builds
print(rcv.algorithm_info("dehaze_dcp"))
print(rcv.list_algorithms(status="review_pending"))
```

`algorithm_info(name)` separates `available`, `distribution_status`, `maturity`, and `verification_scope` (`functional_and_safety`, `safety_and_termination`, `python_composition`, or `unknown`). Memory-safety/termination proofs never imply full functional equivalence or patent clearance.
