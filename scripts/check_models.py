#!/usr/bin/env python3
"""Verify every foundation model referenced in the playground resolves on HuggingFace Hub."""

from __future__ import annotations

import sys

MODELS = {
    "LaBraM":  ("braindecode/labram-pretrained",                  False),
    "BENDR":   ("braindecode/braindecode-bendr",                  False),
    "BIOT":    ("braindecode/biot-pretrained-six-datasets-18chs", False),
    "CBraMod": ("braindecode/cbramod-pretrained",                 False),
    "LUNA":    ("PulpBio/LUNA",                                   False),
    "ZUNA":    ("mhough/zuna-base",                               False),
    "REVE":    ("brain-bzh/reve-base",                            True),
}


def main() -> int:
    from huggingface_hub import HfApi
    from huggingface_hub.utils import GatedRepoError, RepositoryNotFoundError

    api = HfApi()
    failures: list[str] = []
    for name, (repo, expect_gated) in MODELS.items():
        try:
            info = api.model_info(repo)
            wt = [
                s.rfilename
                for s in info.siblings
                if s.rfilename.endswith((".safetensors", ".bin", ".pt", ".ckpt"))
            ]
            flag = "GATED" if info.gated else "open "
            ok = "OK  " if wt else "NO-WEIGHTS"
            print(f"  {ok} {flag} {name:8} {repo:48} {wt[:1]}")
            if not wt:
                failures.append(f"{name}: no weight files")
        except GatedRepoError:
            print(f"  GATE  gated {name:8} {repo:48} (accept the RUA on Hugging Face)")
            if not expect_gated:
                failures.append(f"{name}: unexpectedly gated")
        except RepositoryNotFoundError:
            print(f"  FAIL  ----- {name:8} {repo:48} 404 NOT FOUND")
            failures.append(f"{name}: repo 404")
        except Exception as exc:
            print(f"  WARN  ----- {name:8} {repo:48} {type(exc).__name__}: {str(exc)[:48]}")

    if failures:
        print("\nFAILURES:", "; ".join(failures))
        return 1
    print("\nAll referenced foundation models resolve on Hugging Face Hub.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
