import sys

from .data import download

if __name__ == "__main__":
    download(sys.argv[1] if len(sys.argv) > 1 else "data/multi30k")
    print("ok")
