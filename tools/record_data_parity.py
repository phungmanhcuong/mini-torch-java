"""Records which numbers and which order real PyTorch gives for a seed: the generator, the samplers, random_split and
   the data loader. The file src/test/resources/parity/data/data.json is replayed by the Java test
   src/test/java/minitorch/data/DataParityTest.java (which does not need Python).

   python tools/record_data_parity.py        (needs Python with torch; run it after changing a case below)

   Every case starts from torch.manual_seed or a torch.Generator with a fixed seed. For the cases that use PyTorch's
   global generator, the case also records the next torch.randperm(10) afterwards, so the Java side must use up
   exactly as many random numbers as PyTorch did."""
import json
import pathlib

import torch
from torch.utils.data import (BatchSampler, ConcatDataset, DataLoader, RandomSampler, SequentialSampler,
                              SubsetRandomSampler, TensorDataset, WeightedRandomSampler, random_split)

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "src/test/resources/parity/data"


def after():
    """The next numbers of the global generator: shows how many numbers a case used up."""
    return torch.randperm(10).tolist()


def generator_cases():
    c = []
    g = torch.Generator().manual_seed(42)
    c.append({"name": "randperm", "seed": 42, "n": [1, 2, 5, 10, 100],
              "out": [torch.randperm(n, generator=g).tolist() for n in [1, 2, 5, 10, 100]]})
    g = torch.Generator()
    c.append({"name": "default_seed", "seed": None, "initial_seed": g.initial_seed(),
              "out": torch.randperm(20, generator=g).tolist()})
    g = torch.Generator().manual_seed(7)
    c.append({"name": "randint", "seed": 7, "high": 13, "out": torch.randint(13, (40,), generator=g).tolist()})
    g = torch.Generator().manual_seed(123)
    c.append({"name": "int64", "seed": 123,
              "out": [str(int(torch.empty((), dtype=torch.int64).random_(generator=g))) for _ in range(5)]})
    g = torch.Generator().manual_seed(2**40 + 5)
    c.append({"name": "big_seed", "seed": 2**40 + 5, "out": torch.randperm(10, generator=g).tolist()})
    weights = [0.1, 0.0, 2.0, 1.0, 0.5, 3.0, 0.25]
    g = torch.Generator().manual_seed(5)
    c.append({"name": "multinomial_with", "seed": 5, "weights": weights,
              "out": torch.multinomial(torch.tensor(weights, dtype=torch.double), 30, True, generator=g).tolist()})
    g = torch.Generator().manual_seed(5)
    c.append({"name": "multinomial_without", "seed": 5, "weights": weights,
              "out": [torch.multinomial(torch.tensor(weights, dtype=torch.double), k, False, generator=g).tolist()
                      for k in [1, 3, 6]]})
    return c


def sampler_cases():
    c = []
    data = list(range(10))
    g = torch.Generator().manual_seed(3)
    c.append({"name": "random", "seed": 3, "out": [list(RandomSampler(data, generator=g)) for _ in range(2)]})
    g = torch.Generator().manual_seed(3)
    c.append({"name": "random_more", "seed": 3, "num_samples": 25,
              "out": list(RandomSampler(data, num_samples=25, generator=g))})
    g = torch.Generator().manual_seed(3)
    c.append({"name": "random_replacement", "seed": 3, "num_samples": 70,
              "out": list(RandomSampler(data, replacement=True, num_samples=70, generator=g))})
    torch.manual_seed(8)
    out = list(RandomSampler(data))
    c.append({"name": "random_global", "global_seed": 8, "out": out, "after": after()})
    g = torch.Generator().manual_seed(4)
    indices = [7, 3, 9, 1, 5]
    c.append({"name": "subset_random", "seed": 4, "indices": indices,
              "out": list(SubsetRandomSampler(indices, generator=g))})
    weights = [0.1, 0.0, 2.0, 1.0, 0.5, 3.0, 0.25]
    g = torch.Generator().manual_seed(6)
    c.append({"name": "weighted", "seed": 6, "weights": weights, "num_samples": 12, "replacement": True,
              "out": list(WeightedRandomSampler(weights, 12, generator=g))})
    g = torch.Generator().manual_seed(6)
    c.append({"name": "weighted_without", "seed": 6, "weights": weights, "num_samples": 5, "replacement": False,
              "out": list(WeightedRandomSampler(weights, 5, replacement=False, generator=g))})
    torch.manual_seed(9)
    out = list(WeightedRandomSampler(weights, 8))
    c.append({"name": "weighted_global", "global_seed": 9, "weights": weights, "num_samples": 8,
              "replacement": True, "out": out, "after": after()})
    c.append({"name": "batch", "out": list(BatchSampler(SequentialSampler(data), 4, False))})
    c.append({"name": "batch_drop_last", "out": list(BatchSampler(SequentialSampler(data), 4, True))})
    return c


def split_cases():
    c = []
    for name, lengths in [("split_lengths", [3, 7]), ("split_fractions", [0.3, 0.3, 0.4]),
                          ("split_fractions_round", [0.5, 0.25, 0.25])]:
        n = 10 if name == "split_lengths" else 11
        g = torch.Generator().manual_seed(42)
        parts = random_split(range(n), lengths, generator=g)
        c.append({"name": name, "seed": 42, "n": n, "lengths": lengths, "out": [list(p) for p in parts]})
    torch.manual_seed(1)
    parts = random_split(range(10), [4, 6])
    c.append({"name": "split_global", "global_seed": 1, "n": 10, "lengths": [4, 6], "out": [list(p) for p in parts],
              "after": after()})
    return c


def loader_cases():
    c = []
    ds = TensorDataset(torch.arange(10.0))
    order = lambda loader: [[int(v) for v in batch[0].tolist()] for batch in loader]

    for name, kwargs in [("shuffle", dict(batch_size=3, shuffle=True)),
                         ("shuffle_drop_last", dict(batch_size=3, shuffle=True, drop_last=True)),
                         ("in_order", dict(batch_size=4))]:
        torch.manual_seed(0)
        loader = DataLoader(ds, **kwargs)
        epochs = [order(loader) for _ in range(2)]
        c.append({"name": name, "global_seed": 0, "batch_size": kwargs["batch_size"],
                  "shuffle": kwargs.get("shuffle", False), "drop_last": kwargs.get("drop_last", False),
                  "out": epochs, "after": after()})
    g = torch.Generator().manual_seed(17)
    torch.manual_seed(0)
    loader = DataLoader(ds, batch_size=4, shuffle=True, generator=g)
    epochs = [order(loader) for _ in range(2)]
    c.append({"name": "shuffle_generator", "seed": 17, "global_seed": 0, "batch_size": 4, "shuffle": True,
              "drop_last": False, "out": epochs, "after": after()})
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(2)
    loader = DataLoader(ds, sampler=WeightedRandomSampler([1.0] * 5 + [4.0] * 5, 12, generator=g), batch_size=5)
    c.append({"name": "weighted_loader", "seed": 2, "global_seed": 0, "out": [order(loader)], "after": after()})
    torch.manual_seed(0)
    loader = DataLoader(ConcatDataset([TensorDataset(torch.arange(4.0)), TensorDataset(torch.arange(10.0, 13.0))]),
                        batch_size=2, shuffle=True)
    c.append({"name": "concat_shuffle", "global_seed": 0, "out": [order(loader)], "after": after()})
    return c


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cases = generator_cases() + sampler_cases() + split_cases() + loader_cases()
    text = json.dumps({"torch": torch.__version__, "cases": cases}, indent=None, separators=(",", ":"))
    (OUT / "data.json").write_text(text.replace('},{"name"', '},\n{"name"') + "\n")
    print("wrote", OUT / "data.json", len(cases), "cases")


if __name__ == "__main__":
    main()
