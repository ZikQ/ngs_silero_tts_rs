import collections
import io
import pickle
import sys
import zipfile

DATA = "accentor_new_all_sp/.data/ts_code/0/data.pkl"


class Stub:
    def __init__(self, *args, **kwargs):
        self.args = args

    def __setstate__(self, state):
        self.state = state


class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ("collections", "OrderedDict"):
            return collections.OrderedDict
        return Stub

    def persistent_load(self, pid):
        return None


def find_ngram_dict(obj, seen):
    if id(obj) in seen:
        return None
    seen.add(id(obj))
    if isinstance(obj, dict):
        if len(obj) > 1000 and all(isinstance(k, str) for k in list(obj)[:50]):
            return obj
        children = obj.values()
    elif isinstance(obj, (list, tuple)):
        children = obj
    elif isinstance(obj, Stub):
        children = [*getattr(obj, "args", ()), getattr(obj, "state", None)]
    else:
        return None
    for child in children:
        found = find_ngram_dict(child, seen)
        if found is not None:
            return found
    return None


def main(package, out):
    data = zipfile.ZipFile(package).read(DATA)
    ngrams = find_ngram_dict(SafeUnpickler(io.BytesIO(data)).load(), set())
    if ngrams is None:
        sys.exit("словарь n-грамм не найден")

    ordered = [None] * (max(ngrams.values()) + 1)
    for gram, i in ngrams.items():
        ordered[i] = gram
    if None in ordered:
        sys.exit("в id n-грамм есть пропуски")

    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(ordered) + "\n")
    print(f"{len(ordered)} n-грамм")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
