"""Replace the Git LFS pointer of the weights with the real file (public LFS endpoint, no account)."""
import hashlib
import sys

import requests

OID = "a1d9aada4c6bed7ff7a287a45ef45bf4f8ea2107aae687e37a934b41857a8f4d"
SIZE = 55298312
API = "https://github.com/meng152634/CA2Point.git/info/lfs/objects/batch"


def main(path):
    with open(path, "rb") as f:
        if hashlib.sha256(f.read()).hexdigest() == OID:
            return
    mime = "application/vnd.git-lfs+json"
    answer = requests.post(API, timeout=60, headers={"Accept": mime, "Content-Type": mime}, json={
        "operation": "download", "transfers": ["basic"], "objects": [{"oid": OID, "size": SIZE}]})
    answer.raise_for_status()
    data = requests.get(answer.json()["objects"][0]["actions"]["download"]["href"], timeout=600).content
    if hashlib.sha256(data).hexdigest() != OID:
        sys.exit("wrong checksum of the weights")
    with open(path, "wb") as f:
        f.write(data)


if __name__ == "__main__":
    main(sys.argv[1])
